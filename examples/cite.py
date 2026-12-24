"""Check two pinpoint citations against a single fictional US opinion."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from legal_agent.data.cap import SCHEMA
from legal_agent.tools.cite_cli import lookup


def main() -> None:
    with TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
        root = Path(directory)
        (root / "example.md").write_text(
            "# Example v. Sample\n\n[*102] The panel heard argument in May.\n"
        )
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        db.executescript("""
            CREATE TABLE reporters (key TEXT, slug TEXT);
            INSERT INTO reporters VALUES ('f3d', 'f3d');
            INSERT INTO cases (id, path, reporter, volume, name_abbreviation,
                               court_abbreviation, decision_date, first_page, last_page, citations)
            VALUES (1, 'example.md', 'f3d', '9999', 'Example v. Sample',
                    'Example Circuit', '2019-06-01', '100', '104', '["9999 F.3d 100"]');
            INSERT INTO cites VALUES ('9999 f3d 100', 1, '9999 F.3d 100');
        """)
        for citation in ("9999 F.3d 100, 102", "9999 F.3d 100, 109"):
            print(citation)
            print(lookup(db, root, citation))
            print()


if __name__ == "__main__":
    main()
