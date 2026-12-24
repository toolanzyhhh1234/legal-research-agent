"""Try the agent's search and read tools on a fictional court handbook."""

from pathlib import Path
from tempfile import TemporaryDirectory

from legal_agent.retrieval.bm25 import BM25Index
from legal_agent.tools.corpus import Doc, PassageCorpus


def main() -> None:
    docs = [
        Doc("1", "Registry hours", "The registry opens at 9 am on weekdays."),
        Doc(
            "2", "Excusing jurors", "A juror can request an exemption by writing to the registrar."
        ),
        Doc("3", "Visiting the court", "Visitors enter through the west gate."),
    ]
    with TemporaryDirectory() as directory:
        index = BM25Index.build(
            Path(directory) / "demo.sqlite", ((d.id, d.title, d.text) for d in docs)
        )
        try:
            corpus = PassageCorpus("fictional-handbook", docs, index)
            print(corpus.search("How can a juror request an exemption?"))
            print()
            print(corpus.read("2"))
        finally:
            index.conn.close()


if __name__ == "__main__":
    main()
