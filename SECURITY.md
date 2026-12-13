# Security policy

## Supported versions

Security fixes go into the latest release only. Upgrade with `pip install -U radarbench`.

## Reporting a vulnerability

Please **do not open a public issue** for a security problem: that would tell everyone about
it before a fix exists.

Instead, report it privately through GitHub: open the repository's **Security** tab ->
**Report a vulnerability** (GitHub's private vulnerability reporting). Only the maintainers
can see the report.

Please include what an attacker could do, the steps or a file that reproduces it, and the
version you tested. You should get a first reply within 7 days.

## What counts

RadarBench reads files and data streams from radars and public datasets. The most likely
security problems are therefore in the **readers**: a crafted recording that makes a reader
crash in a way that could be abused, use huge amounts of memory, or write outside the folder
it was asked to. Studio plug-ins are ordinary Python files and run with your full
permissions by design, exactly like any script you run, so only load plug-ins you trust;
that is not a vulnerability.
