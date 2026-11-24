"""List captures, or export one exact request and response into a new private directory."""
import argparse
import json
from pathlib import Path
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', type=Path)
    parser.add_argument('--id', type=int)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if (args.id is None) != (args.out is None):
        parser.error('--id and --out must be supplied together')
    db = sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True)
    if args.id is None:
        print('Recording state:', db.execute('SELECT * FROM state').fetchall())
        for row in db.execute('SELECT id,started,finished,status,error FROM requests ORDER BY id'):
            print(*row, sep='\t')
        return
    row = db.execute('SELECT request,metadata,started,finished,status,error FROM requests WHERE id=?', (args.id,)).fetchone()
    if row is None:
        parser.error('request ID not found')
    args.out.mkdir(mode=0o700, parents=False, exist_ok=False)
    for name in ('request.json', 'response.bin', 'metadata.json'):
        path = args.out / name
        with path.open('xb') as f:
            path.chmod(0o600)
            if name == 'request.json':
                f.write(row[0])
            elif name == 'response.bin':
                for (data,) in db.execute('SELECT data FROM chunks WHERE request_id=? ORDER BY id', (args.id,)):
                    f.write(data)
            else:
                f.write(json.dumps(dict(configuration=json.loads(row[1]), started=row[2], finished=row[3], status=row[4], error=row[5]), indent=2).encode())


if __name__ == '__main__':
    main()
