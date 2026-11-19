"""Weight-free check of the pinned tokenizer and chat template.

This is the packaging regression that the default CI selection missed: Jinja2
absent from the runtime dependency set. Run it in CI and after any fresh clone.

    uv run --frozen python scripts/check_tokenizer_setup.py --fetch
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --frozen python scripts/check_tokenizer_setup.py
"""

import argparse
import json
import sys

from qwenlean.artifacts import MODEL, REVISION, tokenizer_status
from qwenlean.inference.tokens import THINKING_PREFILL


def inspect():
    status = tokenizer_status()
    if status['state'] != 'present':
        raise SystemExit(f'Pinned tokenizer files missing or corrupt: {status.get("mismatched") or status.get("reason")}; '
                         'run with --fetch')
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    if not tokenizer.chat_template:
        raise SystemExit('Pinned tokenizer has no chat template')
    rendered = {}
    for thinking in (True, False):
        text = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': 'Compute 17 * 23.'}],
            tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        rendered['thinking' if thinking else 'nonthinking'] = text
    if not rendered['thinking'].endswith(THINKING_PREFILL):
        raise SystemExit('Thinking template does not end with the pinned prefill')
    if rendered['nonthinking'].endswith(THINKING_PREFILL):
        raise SystemExit('Non-thinking template contains thinking prefill')
    for mode, text in rendered.items():
        if text.count('<|im_start|>') != 2 or text.count('<|im_end|>') != 1:
            raise SystemExit(f'{mode} template has duplicated/missing special tokens')
    eos = {tokenizer.convert_tokens_to_ids(token) for token in ('<|im_end|>', '<|endoftext|>')}
    if None in eos or len(eos) != 2 or any(i >= len(tokenizer) for i in eos):
        raise SystemExit('EOS token metadata is invalid')
    ids = tokenizer.encode(rendered['thinking'], add_special_tokens=False)
    if tokenizer.decode(ids) != rendered['thinking']:
        raise SystemExit('Prompt token round-trip differs')
    template = tokenizer.chat_template
    import hashlib
    return {'status': 'ok', 'model': MODEL, 'revision': REVISION,
            'vocab_size': len(tokenizer), 'eos_token_ids': sorted(eos),
            'template_sha256': hashlib.sha256(template.encode()).hexdigest(),
            'prompt_tokens_thinking': len(ids),
            'prompt_tokens_nonthinking': len(tokenizer.encode(
                rendered['nonthinking'], add_special_tokens=False))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true',
                        help='Download the metadata/tokenizer allowlist only, never weights')
    parser.add_argument('--output', help='Optional new JSON evidence path')
    args = parser.parse_args()
    if args.fetch:
        from huggingface_hub import snapshot_download

        from qwenlean.artifacts import MODEL_FILES

        snapshot_download(MODEL, revision=REVISION, allow_patterns=list(MODEL_FILES))
    result = inspect()
    if args.output:
        from pathlib import Path

        path = Path(args.output)
        if path.exists():
            raise SystemExit(f'Refuse existing evidence file: {path}')
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
