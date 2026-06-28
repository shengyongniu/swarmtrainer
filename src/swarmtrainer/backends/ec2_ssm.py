"""EC2 + SSM backend: run training on a warm multi-GPU box (e.g. g5.12xlarge).

This is the production path used once the GPU vCPU quota lands. It keeps one
EC2 instance warm and fires short `torchrun --nproc_per_node=N` jobs over AWS
Systems Manager (SSM) `send_command` -- no SSH keys, no containers, no image
builds, and only one service quota to fight (vs SageMaker's separate quota).

Design:
  1. Tar the (edited) work dir locally, upload to S3.
  2. SSM RunShellScript: download+extract on the instance, run torchrun with
     nccl, capture stdout.
  3. Poll the SSM command until it terminates; pull stdout back and parse the
     SWARMTRAINER_METRICS sentinel -- identical protocol to the local backend.

boto3 is imported lazily so the rest of SwarmTrainer works without it.
"""

from __future__ import annotations

import io
import os
import tarfile
import time
import uuid

from swarmtrainer.backends.base import RunBackend
from swarmtrainer.metrics import parse_metrics
from swarmtrainer.schema import Backend, RunRequest, RunResult


class Ec2SsmBackend(RunBackend):
    """Run training on a remote EC2 GPU instance via SSM."""

    name = "ec2_ssm"

    def __init__(
        self,
        instance_id: str,
        s3_bucket: str,
        region: str = "us-east-1",
        remote_root: str = "/home/ec2-user/swarmtrainer-runs",
        # Path to the python that has torch+cuda on the instance. The Deep
        # Learning AMI activates pytorch via this interpreter.
        remote_python: str = "/opt/conda/bin/python",
        s3_prefix: str = "swarmtrainer",
        poll_interval_s: float = 5.0,
    ):
        self.instance_id = instance_id
        self.s3_bucket = s3_bucket
        self.region = region
        self.remote_root = remote_root.rstrip("/")
        self.remote_python = remote_python
        self.s3_prefix = s3_prefix.strip("/")
        self.poll_interval_s = poll_interval_s
        self._ssm = None
        self._s3 = None

    # -- lazy clients -------------------------------------------------------
    def _clients(self):
        if self._ssm is None or self._s3 is None:
            try:
                import boto3
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "boto3 is required for the EC2/SSM backend. "
                    "Install with `pip install swarmtrainer[bedrock]`."
                ) from exc
            self._ssm = boto3.client("ssm", region_name=self.region)
            self._s3 = boto3.client("s3", region_name=self.region)
        return self._ssm, self._s3

    def healthcheck(self) -> tuple[bool, str]:
        try:
            ssm, _ = self._clients()
            resp = ssm.describe_instance_information(
                Filters=[{"Key": "InstanceIds", "Values": [self.instance_id]}]
            )
            infos = resp.get("InstanceInformationList", [])
            if not infos:
                return False, f"instance {self.instance_id} not registered with SSM"
            ping = infos[0].get("PingStatus")
            return ping == "Online", f"SSM ping status: {ping}"
        except Exception as exc:  # pragma: no cover - network dependent
            return False, f"SSM healthcheck failed: {exc}"

    # -- packaging ----------------------------------------------------------
    def _tar_workdir(self, work_dir: str) -> bytes:
        """Tar the work dir plus the swarmtrainer package source.

        The bundled training scripts do `from swarmtrainer.metrics import ...`,
        but the remote box has no swarmtrainer install. We ship the package
        source alongside the work dir (under `_pkg/`) and prepend it to
        PYTHONPATH on the remote so the import resolves -- mirroring what the
        local backend does by injecting the repo `src` dir into PYTHONPATH.
        """
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for root, _dirs, files in os.walk(work_dir):
                for f in files:
                    full = os.path.join(root, f)
                    arc = os.path.relpath(full, work_dir)
                    tar.add(full, arcname=arc)
            # swarmtrainer/<...> lives one level up from this backends package.
            pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            for root, _dirs, files in os.walk(pkg_dir):
                if "__pycache__" in root:
                    continue
                for f in files:
                    if f.endswith(".pyc"):
                        continue
                    full = os.path.join(root, f)
                    rel = os.path.relpath(full, os.path.dirname(pkg_dir))
                    tar.add(full, arcname=os.path.join("_pkg", rel))
        return buf.getvalue()

    def run(self, request: RunRequest) -> RunResult:
        ssm, s3 = self._clients()
        nproc = 1 if request.reference else max(1, request.nproc)
        run_id = f"{request.task_id}-{uuid.uuid4().hex[:8]}"
        key = f"{self.s3_prefix}/{run_id}/work.tar.gz"
        remote_dir = f"{self.remote_root}/{run_id}"

        s3.put_object(Bucket=self.s3_bucket, Key=key, Body=self._tar_workdir(request.work_dir))

        train_args = " ".join(request.train_args)
        # Randomize the rendezvous port so the reference (nproc=1) and candidate
        # runs fired back-to-back don't collide on a lingering TIME_WAIT port.
        master_port = 20000 + (uuid.uuid4().int % 20000)
        script = f"""
set -e
mkdir -p {remote_dir}
aws s3 cp s3://{self.s3_bucket}/{key} {remote_dir}/work.tar.gz --region {self.region}
tar -xzf {remote_dir}/work.tar.gz -C {remote_dir}
cd {remote_dir}
export PYTHONPATH={remote_dir}/_pkg:${{PYTHONPATH:-}}
export SWARMTRAINER_BACKEND=ec2_ssm
export NCCL_DEBUG=WARN
{self.remote_python} -m torch.distributed.run \
  --nproc_per_node={nproc} --nnodes=1 --master_port={master_port} \
  {request.entrypoint} {train_args}
"""

        start = time.time()
        send = ssm.send_command(
            InstanceIds=[self.instance_id],
            DocumentName="AWS-RunShellScript",
            Parameters={"commands": [script], "executionTimeout": [str(request.timeout_s)]},
            TimeoutSeconds=60,
        )
        command_id = send["Command"]["CommandId"]

        terminal = {"Success", "Failed", "Cancelled", "TimedOut"}
        status = "Pending"
        stdout = ""
        stderr = ""
        deadline = start + request.timeout_s + 120
        while time.time() < deadline:
            time.sleep(self.poll_interval_s)
            try:
                inv = ssm.get_command_invocation(
                    CommandId=command_id, InstanceId=self.instance_id
                )
            except ssm.exceptions.InvocationDoesNotExist:
                continue
            status = inv["Status"]
            if status in terminal:
                stdout = inv.get("StandardOutputContent", "")
                stderr = inv.get("StandardErrorContent", "")
                break

        duration = time.time() - start
        # Best-effort remote cleanup so the box does not fill up over a sweep.
        try:
            ssm.send_command(
                InstanceIds=[self.instance_id],
                DocumentName="AWS-RunShellScript",
                Parameters={"commands": [f"rm -rf {remote_dir}"]},
                TimeoutSeconds=60,
            )
        except Exception:
            pass

        return RunResult(
            ok=status == "Success",
            returncode=0 if status == "Success" else 1,
            nproc=nproc,
            duration_s=duration,
            stdout=stdout[-20000:],
            stderr=(stderr or f"SSM status: {status}")[-20000:],
            metrics=parse_metrics(stdout),
            backend=Backend.EC2_SSM,
        )
