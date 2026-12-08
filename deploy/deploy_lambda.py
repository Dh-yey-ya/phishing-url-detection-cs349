"""One-command deploy of the demo to AWS Lambda + a public Function URL.

Uses the AWS CLI (already required for credentials) rather than boto3, so the
project gains no extra dependency. Steps: build the zip, put it in S3, then
create/update the CloudFormation stack and print the public URL.

    python deploy/deploy_lambda.py --stack phishing-url-checker
    python deploy/deploy_lambda.py --delete        # tear everything down
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "build" / "phishing-url-checker-lambda.zip"
TEMPLATE = ROOT / "deploy" / "cloudformation-lambda.yaml"


def aws(*args, capture=True, check=True):
    cmd = ["aws", *args]
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if check and r.returncode != 0:
        sys.exit(f"command failed: {' '.join(cmd)}\n{r.stderr or r.stdout}")
    return (r.stdout or "").strip()


def account_and_region(region):
    ident = json.loads(aws("sts", "get-caller-identity", "--output", "json"))
    region = region or aws("configure", "get", "region", check=False) or "us-east-1"
    return ident["Account"], region


def ensure_bucket(bucket, region):
    r = subprocess.run(["aws", "s3api", "head-bucket", "--bucket", bucket],
                       capture_output=True, text=True)
    if r.returncode == 0:
        print(f"  bucket {bucket} already exists")
        return
    print(f"  creating bucket {bucket} in {region}")
    args = ["s3api", "create-bucket", "--bucket", bucket, "--region", region]
    if region != "us-east-1":
        args += ["--create-bucket-configuration", f"LocationConstraint={region}"]
    aws(*args)
    aws("s3api", "put-public-access-block", "--bucket", bucket,
        "--public-access-block-configuration",
        "BlockPublicAcls=true,IgnorePublicAcls=true,"
        "BlockPublicPolicy=true,RestrictPublicBuckets=true")


def stack_status(stack, region):
    r = subprocess.run(["aws", "cloudformation", "describe-stacks",
                        "--stack-name", stack, "--region", region,
                        "--query", "Stacks[0].StackStatus", "--output", "text"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="phishing-url-checker")
    ap.add_argument("--region", default=None)
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--memory", type=int, default=1024)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--delete", action="store_true")
    args = ap.parse_args()

    account, region = account_and_region(args.region)
    bucket = args.bucket or f"{args.stack}-{account}-{region}"

    if args.delete:
        print(f"deleting stack {args.stack} in {region}")
        aws("cloudformation", "delete-stack", "--stack-name", args.stack,
            "--region", region)
        aws("cloudformation", "wait", "stack-delete-complete",
            "--stack-name", args.stack, "--region", region)
        print("stack deleted. Emptying and removing the code bucket ...")
        subprocess.run(["aws", "s3", "rm", f"s3://{bucket}", "--recursive"],
                       capture_output=True, text=True)
        subprocess.run(["aws", "s3api", "delete-bucket", "--bucket", bucket,
                        "--region", region], capture_output=True, text=True)
        print("done - nothing left running.")
        return 0

    if not args.skip_build or not ZIP.exists():
        print("[1/4] building deployment package")
        subprocess.run([sys.executable, str(ROOT / "deploy" / "build_lambda_zip.py")],
                       check=True)
    else:
        print("[1/4] using existing package")

    print(f"[2/4] staging code in S3 (account ****{account[-4:]}, region {region})")
    ensure_bucket(bucket, region)
    key = f"{int(time.time())}-phishing-url-checker-lambda.zip"
    aws("s3", "cp", str(ZIP), f"s3://{bucket}/{key}", "--only-show-errors")
    print(f"  uploaded s3://{bucket}/{key}")

    print(f"[3/4] deploying CloudFormation stack '{args.stack}'")
    status = stack_status(args.stack, region)
    if status == "ROLLBACK_COMPLETE":
        print("  previous attempt failed; removing the empty stack first")
        aws("cloudformation", "delete-stack", "--stack-name", args.stack,
            "--region", region)
        aws("cloudformation", "wait", "stack-delete-complete",
            "--stack-name", args.stack, "--region", region)
    aws("cloudformation", "deploy",
        "--template-file", str(TEMPLATE),
        "--stack-name", args.stack,
        "--region", region,
        "--capabilities", "CAPABILITY_IAM",
        "--parameter-overrides",
        f"CodeBucket={bucket}", f"CodeKey={key}", f"MemorySize={args.memory}",
        capture=False)

    print("[4/4] fetching the public URL")
    url = aws("cloudformation", "describe-stacks", "--stack-name", args.stack,
              "--region", region, "--output", "text",
              "--query", "Stacks[0].Outputs[?OutputKey=='DemoUrl'].OutputValue")
    print("\n" + "=" * 70)
    print(f"  demo is live: {url}")
    print(f"  health check: {url.rstrip('/')}/healthz")
    print(f"  tear down   : python deploy/deploy_lambda.py --stack {args.stack} --delete")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
