# Deploying the demo on AWS

Short answer: **yes**, and the cheapest route costs effectively nothing for a
class demo. Everything needed is already in this folder.

The demo is a small Flask app that loads a 3.5 MB model bundle and scores a
hostname with NumPy. There is no database, no GPU and no background work, so it
fits the simplest serverless option well.

---

## Which option to pick

| Option | Public HTTPS URL | Idle cost | Cold start | Best for |
|---|---|---|---|---|
| **Lambda + Function URL** (recommended) | yes, automatic | **$0** | ~1–2 s first hit | a class demo that is idle most of the time |
| App Runner | yes, automatic | ~$5–10 / month | none | a demo that must respond instantly, always |
| ECS Fargate + ALB | needs an ALB | ~$18+ / month | none | production-shaped deployments |
| EC2 (t4g.micro) | you set up TLS | ~$3–6 / month | none | full control of the box |

For this project, **Lambda + Function URL** is the right default:

* The AWS free tier includes 1M Lambda requests and 400,000 GB-seconds per
  month. A demo answering a few thousand requests stays inside it.
* Nothing runs when nobody is using it, so an idle demo costs $0.
* A Function URL gives an HTTPS endpoint directly — no API Gateway, no load
  balancer, no VPC, no certificate to manage.

The only real drawback is a ~1–2 s cold start on the first request after a
quiet period, which is fine for a demo (and avoidable with provisioned
concurrency, which does cost money).

---

## Deploy it (one command)

Requires the AWS CLI, already configured (`aws configure`). No Docker needed —
the build pulls Linux (`manylinux`) wheels directly.

```bash
python deploy/deploy_lambda.py --stack phishing-url-checker
```

This will:

1. build `build/phishing-url-checker-lambda.zip` (~19 MB zipped, 64 MB unpacked);
2. create a private S3 bucket and upload the package;
3. deploy the CloudFormation stack in `deploy/cloudformation-lambda.yaml`;
4. print the public HTTPS URL.

Check it:

```bash
curl https://<your-url>/healthz
curl -X POST https://<your-url>/api/check \
     -H 'Content-Type: application/json' \
     --data '{"url":"http://paypal.com.secure-login.tk/verify"}'
```

Tear it down completely (stack, function, logs, bucket):

```bash
python deploy/deploy_lambda.py --stack phishing-url-checker --delete
```

### What gets created

* one Lambda function (`python3.12`, 1024 MB, 30 s timeout)
* its IAM execution role (CloudWatch Logs only — no other permissions)
* a public Function URL (`AuthType: NONE`)
* a CloudWatch log group with 14-day retention

`AuthType: NONE` means **anyone with the link can call it**. That is the point
of a demo, but it is also a public endpoint in your account: tear it down when
you are done, or set `AuthType: AWS_IAM` in the template to require signed
requests.

---

## Alternative: App Runner (always warm)

Use this if you want no cold start. It builds a container and runs it
continuously, so it bills while idle.

```bash
# build and push the image
aws ecr create-repository --repository-name phishing-url-checker
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGION=$(aws configure get region)
REPO="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/phishing-url-checker"

aws ecr get-login-password --region "$REGION" \
  | docker login --username AWS --password-stdin "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"

docker build -f deploy/Dockerfile -t "$REPO:latest" .
docker push "$REPO:latest"
```

Then create an App Runner service from that image in the console (or with
`aws apprunner create-service`), port **8080**, health check path **/healthz**.

`deploy/apprunner.yaml` is included for App Runner's source-based deployment,
which builds from a connected GitHub repository instead of from ECR — useful if
you would rather not build images locally.

A `deploy/Dockerfile.lambda` is also provided if you prefer to ship Lambda as a
container image rather than a zip.

---

## Notes and gotchas

* **Region.** Everything deploys to your configured default region
  (`aws configure get region`). Pass `--region` to override.
* **Package size.** Only Flask and NumPy ship. scikit-learn, pandas, SciPy and
  matplotlib are training-only; including them would push the package past the
  Lambda limits for no benefit.
* **Architecture.** The default build targets `x86_64`. For cheaper Graviton
  Lambda, rebuild with
  `python deploy/build_lambda_zip.py --platform manylinux2014_aarch64` and set
  `Architecture: arm64` in the template.
* **Cost safety.** Set a budget alert before leaving anything running:
  `aws budgets create-budget` or Billing → Budgets in the console.
* **This is a demo, not a security control.** At the operating point shipped,
  the model misses more than half of phishing domains and flags roughly 1 in 20
  legitimate sites. The page says so; please keep that caveat if you share the
  link.
