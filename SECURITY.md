# Security policy

This is a research library that runs on your own machine, on data you give it. It
places no orders and holds no broker credentials.

## Reporting a vulnerability

Please do not open a public issue for a security problem. If this repository's
**Security** tab offers "Report a vulnerability", use that: it keeps the report
private until there is a fix. If it does not, open an issue that asks for a
private channel and says nothing about the problem itself.

What helps: the version or commit, what an attacker would gain, and the
smallest reproduction you can manage.

This is a maintained project, not a funded programme with a service level. It
will tell you honestly where a report stands.

## What counts

**In scope**

- Code execution or file access beyond what a function was asked to do, for example
  through a crafted CSV, EDGAR response or experiment database.
- Changing or removing a registered trial, holdout look or run record without the
  record showing it.
- A vulnerable dependency that this project's own code makes reachable.

**Out of scope**

- A wrong statistic. That is a bug, and a public issue is the right place for it.
- Losses from trading on a result. Nothing here is investment advice.

## How the project guards itself

Static security rules run on every change, and the dependencies are audited every
week. The full list is in [docs/STANDARDS.md](docs/STANDARDS.md).
