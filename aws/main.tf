# Une fonction Lambda et son adresse publique. Coût nul au repos.

terraform {
  required_version = ">= 1.9"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.7"
    }
  }
}

variable "compte" {
  description = "Numéro du compte AWS. Terraform refuse d'agir sur un autre compte."
  type        = string
}

variable "region" {
  type    = string
  default = "us-east-2"
}

provider "aws" {
  region              = var.region
  allowed_account_ids = [var.compte]
  default_tags {
    tags = { Projet = "chiffres" }
  }
}

data "archive_file" "code" {
  type        = "zip"
  source_dir  = "${path.module}/fonction"
  output_path = "${path.module}/fonction.zip"
  excludes    = ["__pycache__/**"]
}

# Le rôle ne permet que d'écrire le journal de la fonction.
data "aws_iam_policy_document" "confiance" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "fonction" {
  name               = "chiffres"
  assume_role_policy = data.aws_iam_policy_document.confiance.json
}

data "aws_iam_policy_document" "journal" {
  statement {
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.fonction.arn}:*"]
  }
}

resource "aws_iam_role_policy" "journal" {
  name   = "journal"
  role   = aws_iam_role.fonction.id
  policy = data.aws_iam_policy_document.journal.json
}

resource "aws_cloudwatch_log_group" "fonction" {
  name              = "/aws/lambda/chiffres"
  retention_in_days = 7
}

resource "aws_lambda_function" "fonction" {
  function_name    = "chiffres"
  role             = aws_iam_role.fonction.arn
  runtime          = "python3.13"
  architectures    = ["arm64"]
  handler          = "fonction.repondre"
  filename         = data.archive_file.code.output_path
  source_code_hash = data.archive_file.code.output_base64sha256
  timeout          = 5
  memory_size      = 256

  # Plafond de la dépense en cas d'abus de l'adresse publique.
  reserved_concurrent_executions = 2

  # Seules les erreurs sont écrites : un journal par requête coûterait plus que le calcul.
  logging_config {
    log_format            = "JSON"
    application_log_level = "ERROR"
    system_log_level      = "WARN"
  }

  depends_on = [aws_iam_role_policy.journal, aws_cloudwatch_log_group.fonction]
}

resource "aws_lambda_function_url" "fonction" {
  function_name      = aws_lambda_function.fonction.function_name
  authorization_type = "NONE"
}

# Une adresse publique demande les deux autorisations ; la seconde ne vaut que par l'adresse.
resource "aws_lambda_permission" "adresse" {
  statement_id           = "adresse-publique"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.fonction.function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "appel" {
  statement_id             = "appel-par-l-adresse"
  action                   = "lambda:InvokeFunction"
  function_name            = aws_lambda_function.fonction.function_name
  principal                = "*"
  invoked_via_function_url = true
}

output "adresse" {
  value = aws_lambda_function_url.fonction.function_url
}
