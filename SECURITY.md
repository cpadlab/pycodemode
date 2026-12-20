# Security Policy

We take the security of **pycodemode** seriously. We appreciate your efforts to responsibly disclose vulnerabilities in a coordinated manner.

---

## Supported Versions

pycodemode is currently in pre-release development. Only the latest published version receives security patches.

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1   | :x:                |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub Issues, Discussions, or Pull Requests.**

### Reporting Procedure

1. **GitHub Private Vulnerability Reporting (Preferred):**
   Go to the **Security** tab of the GitHub repository, select **Advisories**, and click **"Report a vulnerability"** to open a private advisory.

2. **Email:**
   If the option above is unavailable or you prefer not to use it, please send an email to:
   📧 **cpadlab@gmail.com**

### Information to Include

To help us triage and resolve the issue faster, please include as much detail as possible:

* Type of vulnerability and potential attack vectors.
* Affected component or module (e.g., `src/pycodemode/runtime/sandbox.py`).
* Clear step-by-step instructions to reproduce the issue (sample code, test payloads, or a minimal PoC).
* Potential impact if the vulnerability is exploited.
* Versions of Python and `pycodemode` being used.

---

## Scope: the sandbox

The `run_code` sandbox executes model-generated code in-process with AST validation, restricted builtins and a line-level timeout. This is documented containment for cooperative or careless code, **not a security boundary against hostile code**: determined Python code can escape an in-process `exec`, and running untrusted code requires a separate subprocess or container.

Reports that demonstrate an escape are still welcome and will be triaged, especially if they show the containment failing more easily than documented, but please note that "the in-process sandbox can be escaped by hostile code" is a known, documented limitation rather than a vulnerability by itself.

What is always in scope:

* Credentials or tokens leaking into generated code, logs or error messages.
* Generated code calling tools or reaching servers beyond the ones explicitly bound.
* The client or generator executing anything beyond the MCP calls the user asked for.

---

## Response Process

* **Acknowledgement:** We will acknowledge receipt of your report within 48 to 72 business hours.
* **Triage & Remediation:** We will assess the severity, work on a fix in a private branch, and prepare a patch release.
* **Public Disclosure:** Once the fix is published on PyPI, we will release a GitHub Security Advisory and credit your contribution (unless you prefer to remain anonymous).
