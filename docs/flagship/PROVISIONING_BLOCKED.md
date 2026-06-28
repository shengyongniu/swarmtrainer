# GPU Flagship — Provisioning Blocked by IAM/S3/SSM Permissions

> **RESOLVED (2026-06-28).** AWS was unblocked — the `cursor` IAM user now has
> `AdministratorAccess`. The flagship GPU phase ran end to end: a `g5.12xlarge`
> (4× A10G) was provisioned via the steps below, all five tasks were solved on
> real NCCL, and `slow_ddp` was made correct and ~3.6× faster with both the
> rule-based brain and Bedrock Claude **Opus 4.8** (`us.anthropic.claude-opus-4-8`).
> See **[`README.md`](./README.md)** and **[`LEADERBOARD_GPU.md`](./LEADERBOARD_GPU.md)**
> for results. The instance (`i-03edc903e4f30b6f8`) is **STOPPED**, not terminated.
> This document is kept as the historical record of the original blocker.

Status: **BLOCKED before launch.** The flagship GPU phase could not run because the
configured IAM user (`arn:aws:iam::398283882723:user/cursor`, us-west-2) lacks the
permissions the `ec2_ssm` backend depends on. Per the project's cost-discipline rule,
**no g5.12xlarge was launched** — launching one would burn ~$5.67/hr on a box that
cannot be reached or fed code. **$0.00 GPU spend.**

This is a console/admin action to fix (a human with IAM admin must grant the perms
below or pre-create the resources), analogous to the "Bedrock model access is a
console action you cannot do" note in the task brief.

## What the `cursor` user CAN do (verified)
- `ec2:RunInstances` — dry-run succeeded for `g5.12xlarge` + AMI `ami-056a6528a8e587ebf`.
- `ec2:CreateSecurityGroup` / `CreateTags` — created `sg-0246a2dfbd092ad81`
  (`swarmtrainer-gpu-sg`, vpc-91091bf4). Left in place for reuse; it is free.
- `ec2:Describe*` — instances, images, subnets, vpcs, instance-types.
- `ssm:ListCommands` (read only).
- `bedrock-runtime:InvokeModel` — returned `ValidationException` on an empty body
  (i.e. authorized; would work with a real payload). Untestable end-to-end without a box.

## What is DENIED (each blocks the pipeline)
| Pipeline need | API | Result |
|---|---|---|
| IAM role for the instance | `iam:CreateRole` | AccessDenied |
| Instance profile | `iam:CreateInstanceProfile` | AccessDenied |
| Attach AmazonSSMManagedInstanceCore | `iam:AttachRolePolicy` | AccessDenied |
| Pass a role to EC2 | `iam:PassRole` | (no role exists to pass) |
| S3 staging bucket | `s3:CreateBucket` | AccessDenied |
| List buckets | `s3:ListAllMyBuckets` | AccessDenied |
| **Run torchrun on the box** | **`ssm:SendCommand`** | **AccessDenied** |
| Check SSM Online status | `ssm:DescribeInstanceInformation` | AccessDenied |

Also confirmed: no instance profile exists (common SSM profile names all return
"Invalid IAM Instance Profile name"), and no `swarmtrainer*` S3 bucket exists (all 404).

`ssm:SendCommand` is the hard stop: `Ec2SsmBackend.run()` launches training via
`ssm.send_command(...)`. Even with a profile + bucket, the `cursor` user could not
dispatch a single command.

> Note: a `g5.xlarge` `i-00b34e0859e517059` is running in this account, but it belongs
> to project **StardewVLA** (tag), has no instance profile, and is only 1 GPU. It is
> NOT ours — do not stop/terminate it.

## Resources picked (ready to use once unblocked)
- AMI: `ami-056a6528a8e587ebf` — Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.12
  (Ubuntu 24.04) 20260627, x86_64, root `/dev/sda1`. Newest PyTorch 2.x GPU DLAMI in us-west-2.
- Instance type: `g5.12xlarge` (4x A10G, confirmed via describe-instance-types).
- Region: us-west-2. Subnet (default, us-west-2a): `subnet-e979439e`. VPC `vpc-91091bf4`.
- Security group: `sg-0246a2dfbd092ad81` (SSM-only, no inbound needed).
- Intended bucket: `swarmtrainer-artifacts-398283882723-us-west-2`.
- Intended role / instance profile: `swarmtrainer-ec2-ssm`.
- Remote python on this DLAMI (Ubuntu 24.04 PyTorch 2.12): `/opt/pytorch/bin/python`
  (typical for recent OSS DLAMIs; verify with `which python` after first boot — the
  base conda/venv that has CUDA torch). `ec2_ssm.py` defaults to `/opt/conda/bin/python`
  and `remote_root=/home/ec2-user/...`; on Ubuntu the user is `ubuntu`, so pass
  `--remote-python /opt/pytorch/bin/python` and note `remote_root` writes under
  `/home/ec2-user` (still works since SSM runs as root and mkdir -p creates it).

## How to unblock (run as an IAM admin / in the console)

### 1. Create the IAM role + instance profile
```bash
cat > /tmp/trust.json <<'EOF'
{ "Version":"2012-10-17","Statement":[{"Effect":"Allow",
  "Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}] }
EOF
aws iam create-role --role-name swarmtrainer-ec2-ssm \
  --assume-role-policy-document file:///tmp/trust.json
aws iam attach-role-policy --role-name swarmtrainer-ec2-ssm \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
cat > /tmp/s3pol.json <<'EOF'
{ "Version":"2012-10-17","Statement":[{"Effect":"Allow",
  "Action":["s3:GetObject","s3:PutObject","s3:ListBucket","s3:DeleteObject"],
  "Resource":["arn:aws:s3:::swarmtrainer-artifacts-398283882723-us-west-2",
              "arn:aws:s3:::swarmtrainer-artifacts-398283882723-us-west-2/*"]}] }
EOF
aws iam put-role-policy --role-name swarmtrainer-ec2-ssm \
  --policy-name swarmtrainer-s3 --policy-document file:///tmp/s3pol.json
# (optional, for --brain bedrock from the box) also attach Bedrock invoke:
# aws iam put-role-policy --role-name swarmtrainer-ec2-ssm --policy-name swarmtrainer-bedrock \
#   --policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":["bedrock:InvokeModel","bedrock:InvokeModelWithResponseStream"],"Resource":"*"}]}'
aws iam create-instance-profile --instance-profile-name swarmtrainer-ec2-ssm
aws iam add-role-to-instance-profile --instance-profile-name swarmtrainer-ec2-ssm \
  --role-name swarmtrainer-ec2-ssm
```

### 2. Create the S3 bucket
```bash
aws s3api create-bucket --bucket swarmtrainer-artifacts-398283882723-us-west-2 \
  --region us-west-2 --create-bucket-configuration LocationConstraint=us-west-2
```

### 3. Grant the `cursor` user (or whoever runs SwarmTrainer locally) SSM + S3 + PassRole
Attach an inline policy to user `cursor`:
```json
{ "Version":"2012-10-17","Statement":[
  {"Effect":"Allow","Action":["ssm:SendCommand","ssm:GetCommandInvocation",
    "ssm:DescribeInstanceInformation","ssm:ListCommands"],"Resource":"*"},
  {"Effect":"Allow","Action":["s3:GetObject","s3:PutObject","s3:ListBucket","s3:DeleteObject"],
    "Resource":["arn:aws:s3:::swarmtrainer-artifacts-398283882723-us-west-2",
                "arn:aws:s3:::swarmtrainer-artifacts-398283882723-us-west-2/*"]},
  {"Effect":"Allow","Action":"iam:PassRole",
    "Resource":"arn:aws:iam::398283882723:role/swarmtrainer-ec2-ssm"}
]}
```

### 4. Launch (idempotent — only if none tagged swarmtrainer-gpu is running)
```bash
aws ec2 run-instances --region us-west-2 \
  --image-id ami-056a6528a8e587ebf --instance-type g5.12xlarge \
  --iam-instance-profile Name=swarmtrainer-ec2-ssm \
  --security-group-ids sg-0246a2dfbd092ad81 --subnet-id subnet-e979439e \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":200,"VolumeType":"gp3"}}]' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=swarmtrainer-gpu},{Key=project,Value=swarmtrainer}]' \
  --query "Instances[0].InstanceId" --output text
# wait until running + SSM Online:
aws ec2 wait instance-running --region us-west-2 --instance-ids <ID>
aws ssm describe-instance-information --region us-west-2 \
  --filters Key=InstanceIds,Values=<ID> --query "InstanceInformationList[0].PingStatus"
```

### 5. Verify GPUs (via SSM) then run the pipeline
```bash
aws ssm send-command --region us-west-2 --instance-ids <ID> \
  --document-name AWS-RunShellScript \
  --parameters 'commands=["nvidia-smi -L","/opt/pytorch/bin/python -c \"import torch;print(torch.cuda.device_count())\""]'
# Expect 4 GPUs / torch.cuda.device_count()==4

swarmtrainer run broken_allreduce --brain rule_based --backend ec2_ssm --nproc 4 \
  --instance-id <ID> --s3-bucket swarmtrainer-artifacts-398283882723-us-west-2 \
  --region us-west-2 --remote-python /opt/pytorch/bin/python \
  --out runs/gpu_broken_allreduce_rule.json
```

## Bedrock note (for `--brain bedrock`)
`bedrock:ListFoundationModels` is denied to `cursor`, so the model list couldn't be
enumerated. `BedrockBrain` defaults to `anthropic.claude-sonnet-4-5-20250929-v1:0`
(Sonnet 4.5) — the CLI `run` command does **not** expose a `--model-id`, so today
`--brain bedrock` would use Sonnet 4.5, **not** Opus. To run the requested Opus model
you must either (a) add a `--bedrock-model-id` CLI option threaded into `make_brain`,
or (b) change the `BedrockBrain` default. Whichever Claude is used must be enabled for
the account in the Bedrock console (us-west-2). Recommended to enable: a Claude Opus
4.x inference profile, falling back to Sonnet 4.5. The instance role needs
`bedrock:InvokeModel` (commented stanza in step 1).
