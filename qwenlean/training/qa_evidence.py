"""Versioned publisher-QA evidence for the bounded human-reference approval.

v1 is the originally recorded artifact. It is not present on this workstation and
is still refused: its hash is never replaced. v2 is a separately captured,
hash-pinned copy of the same publisher page, adopted by explicit user approval on
2026-11-19. Choosing v2 changes the approval records and therefore the approved
dataset hashes; the v1 manifest, report and hashes remain untouched.
"""

from dataclasses import dataclass

GSM8K_QA_URL = 'https://arxiv.org/html/2110.14168v2'
V1_DIRECTORY = 'data/raw/external-permissions-20261012/gsm8k-human-qa-paper.html'
V2_DIRECTORY = 'data/raw/external-permissions-20261012/gsm8k-human-qa-paper-v2.html'


@dataclass(frozen=True)
class PublisherQAEvidence:
    version: str
    sha256: str
    path: str
    status: str
    note: str
    captured_utc: str | None = None

    def as_record(self):
        return {'version': self.version, 'sha256': self.sha256, 'url': GSM8K_QA_URL,
                'path': self.path, 'status': self.status, 'captured_utc': self.captured_utc,
                'note': self.note}


V1 = PublisherQAEvidence(
    version='v1',
    sha256='4ea90b1486ef0cb823e899b36b9c396a9f893b8ad8bf83bdec65a8555d1274cf',
    path=V1_DIRECTORY,
    status='historical_unrecovered_here',
    note='Originally recorded approval evidence. Absent on this workstation; the live page '
         'hashes differently. Never substituted.')
V2 = PublisherQAEvidence(
    version='v2',
    sha256='3a5b3ca33cf8813e73609e7503a23f5edc0628b5aa9398b8fd0024787ec5a7b3',
    path=V2_DIRECTORY,
    status='captured_and_pinned',
    captured_utc='2026-11-19T17:05:00Z',
    note='Separately captured copy of the same publisher page, adopted by explicit user '
         'approval after v1 could not be recovered. Review basis and scope are unchanged.')

EVIDENCE = {'v1': V1, 'v2': V2}
DEFAULT_VERSION = 'v1'


def evidence(version=None):
    version = version or DEFAULT_VERSION
    try:
        return EVIDENCE[version]
    except KeyError:
        raise ValueError(f'Unknown publisher QA evidence version: {version}') from None


def require_captured(version=None):
    """A historically unrecorded artifact cannot authorize an approval."""
    selected = evidence(version)
    if selected.status != 'captured_and_pinned':
        raise ValueError(
            f'Publisher QA evidence {selected.version} is not present and pinned '
            f'({selected.status}); supply the exact archived file or select an approved '
            'captured version')
    return selected
