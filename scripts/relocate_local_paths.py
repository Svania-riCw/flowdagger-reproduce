"""Relocate the recorded machine paths; dry-run by default, never edit upstream/evidence."""
import argparse
from pathlib import Path

OLD_WORKSPACE = '/2025233210/lmx'
OLD_PROJECT = OLD_WORKSPACE + '/paper_reproduction_2607_08877'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    workspace = args.workspace.resolve()
    files = [p for p in (root / 'robotwin_flowdagger').iterdir() if p.suffix in ('.py', '.sh')]
    files.append(root / 'experiment_config.json')
    changed = []
    for path in sorted(files):
        text = path.read_text()
        updated = text.replace(OLD_PROJECT, str(root)).replace(OLD_WORKSPACE, str(workspace))
        if updated != text:
            changed.append(path.relative_to(root).as_posix())
            if args.apply:
                path.write_text(updated)
    print('Applied' if args.apply else 'Would update', len(changed), 'files:')
    print('\n'.join(changed))
    if not args.apply:
        print('Use --apply to write these changes; official source and archived results are never changed.')


if __name__ == '__main__':
    main()
