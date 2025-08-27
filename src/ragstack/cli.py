from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich import print

from .config import Settings, ensure_dirs
from .pipeline import RAGPipeline


app = typer.Typer(help="CLI for RAG pipeline")


@app.command()
def index(data_dir: str = typer.Option(None, help="Directory with .txt/.md files")):
    settings = Settings()
    ensure_dirs(settings)
    pipe = RAGPipeline(settings)
    n = pipe.index_corpus(data_dir)
    print(f"[green]Indexed {n} chunks into {settings.index_dir}[/green]")


@app.command()
def query(question: str):
    settings = Settings()
    ensure_dirs(settings)
    pipe = RAGPipeline(settings)
    try:
        pipe.load_index()
    except Exception:
        print("[yellow]Index missing, building from data_dir...[/yellow]")
        pipe.index_corpus()

    async def _run():
        res = await pipe.aquery(question)
        print("\n[bold]Answer:[/bold]\n" + res["answer"])
        print("\n[bold]Sources:[/bold]")
        for s in res["sources"]:
            print(f"- {s.get('metadata',{}).get('source','unknown')}")

    asyncio.run(_run())


if __name__ == "__main__":
    app()

