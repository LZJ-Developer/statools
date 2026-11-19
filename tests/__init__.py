"""The acceptance checks, and the one place their exit codes are defined.

Every ``check_*.py`` in this directory is a script whose **exit code is its
verdict** -- ``check_all`` reads nothing else. The four verdicts:

=====  =====================================================================
code   meaning
=====  =====================================================================
0      the check ran everything it set out to run and every comparison held
77     the check could not run part of itself -- a reference implementation or
       a fixture it needs is absent -- and every comparison that *did* run
       held. This is not a pass: the skipped part is unverified
other  a comparison failed, or the script died before it could compare
=====  =====================================================================

77 is automake's convention for a skipped test. The value lives here because
two sides have to agree on it: the checks raise it, ``check_all`` recognises
it, and a bare literal repeated in both would drift.

A skip is legitimate for a development run -- ``pip install -e ".[cluster]"``
is a deliberate choice -- and is never legitimate for release acceptance,
where the evidence record may not have holes. That is what
``python -m tests.check_all --strict`` expresses.
"""

SKIP = 77
