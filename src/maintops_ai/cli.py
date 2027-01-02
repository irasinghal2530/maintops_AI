"""
The single command line entry point: `uv run maintops-ai <command>`.

Each command imports what it needs when it runs, so `simulate` doesn't wait for PyTorch and a
production install without the ingestion packages can still answer questions.
"""

import argparse
import json
import logging
import sys

INGEST_STEPS = ("parse", "chunk", "embed")


def ask(args) -> int:
    from maintops_ai.rag.generator import AnswerGenerator

    generator = AnswerGenerator()
    try:
        result = generator.answer(args.question, source=args.manual)
    finally:
        generator.close()
    print(f"Q: {args.question}\n\n{result['answer']}\n\nSources:")
    for c in result["citations"]:
        print(f"  [{c['n']}] {c['manual']} | {c['section']} | pages {c['pages']}")
    return 0


def search(args) -> int:
    from maintops_ai.rag.retriever import METHODS, Retriever

    retriever = Retriever()
    try:
        for method in [args.method] if args.method else METHODS:
            print(f"\n=== {method.upper()} ===")
            hits = retriever.search(args.question, source=args.manual, method=method)
            for rank, hit in enumerate(hits, start=1):
                print(f"{rank}. [{hit['score']:.3f}] {hit['section']} | pages {hit['pages']}")
                print(f"   {hit['text'][:160].replace(chr(10), ' ')}")
    finally:
        retriever.close()
    return 0


def agent(args) -> int:
    from maintops_ai.agent.agent import ToolAgent

    tool_agent = ToolAgent()
    try:
        result = tool_agent.run(args.question)
    finally:
        tool_agent.close()
    for step in result["trace"]:
        print(f"-> {step['tool']}({json.dumps(step['args'])})" + ("  ERROR" if "error" in step["result"] else ""))
    print(f"\n{result['answer']}")
    return 0


def check_step(step: str) -> bool:
    """Validate the saved output of one ingestion step."""
    if step == "parse":
        from maintops_ai.rag.ingestion.parser_validator import validate_all
    elif step == "chunk":
        from maintops_ai.rag.ingestion.chunk_validator import validate_all
    else:
        from maintops_ai.rag.ingestion.embedding_validator import validate_all
    return validate_all()


def run_step(step: str) -> None:
    if step == "parse":
        from maintops_ai.rag.ingestion.parser import ingest_manuals
        ingest_manuals()
    elif step == "chunk":
        from maintops_ai.rag.ingestion.chunker import chunk_all
        chunk_all()
    else:
        from maintops_ai.rag.ingestion.embedder import embed_all
        embed_all()


def ingest(args) -> int:
    """Run the steps in order, validating each one; a failed step stops the pipeline."""
    for step in INGEST_STEPS if args.step == "all" else (args.step,):
        print(f"\n=== {step.upper()}{' (check only)' if args.check else ''} ===")
        if not args.check:
            run_step(step)
        if not check_step(step):
            return 1
    return 0


def simulate(args) -> int:
    from maintops_ai.equipment.simulate import build

    build()
    return 0


def eval_retrieval(args) -> int:
    from maintops_ai.evaluation.retrieval import validate_all
    from maintops_ai.rag.retriever import METHODS

    return 0 if validate_all(args.methods or list(METHODS)) else 1


def eval_answers(args) -> int:
    from maintops_ai.evaluation.answers import validate_all

    return 0 if validate_all(args.limit, measure=args.measure, save_baseline=args.save_baseline) else 1


def eval_agent(args) -> int:
    from maintops_ai.evaluation.agent import validate_all

    return 0 if validate_all(args.ids or None) else 1


def eval_anomaly(args) -> int:
    from maintops_ai.evaluation.anomaly import run

    run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="maintops-ai", description="Evidence-grounded motor maintenance assistant")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(group, name: str, function, help_text: str) -> argparse.ArgumentParser:
        command = group.add_parser(name, help=help_text)
        command.set_defaults(function=function)
        return command

    command = add(commands, "ask", ask, "RAG only: answer from the manuals, with citations")
    command.add_argument("question")
    command.add_argument("--manual", help="search only this manual, e.g. maint_data")

    command = add(commands, "search", search, "RAG only: show the retrieved chunks, no LLM")
    command.add_argument("question")
    command.add_argument("--manual", help="search only this manual, e.g. maint_data")
    command.add_argument("--method", choices=("dense", "sparse", "hybrid", "hybrid_rerank"), help="default: all")

    command = add(commands, "agent", agent, "tool-calling agent: equipment data and manuals")
    command.add_argument("question")

    command = add(commands, "ingest", ingest, "build the manual index, validating each step")
    command.add_argument("step", nargs="?", choices=(*INGEST_STEPS, "all"), default="all")
    command.add_argument("--check", action="store_true", help="only validate existing output")

    add(commands, "simulate", simulate, "rebuild the synthetic equipment database")

    evals = commands.add_parser("eval", help="measure quality").add_subparsers(dest="target", required=True)
    add(evals, "retrieval", eval_retrieval, "retrieval methods").add_argument("methods", nargs="*")
    command = add(evals, "answers", eval_answers, "RAG scorecard: recall, MRR, correctness, latency, cost")
    command.add_argument("limit", nargs="?", type=int, help="only the first N questions")
    command.add_argument("--measure", action="store_true", help="re-ask saved replies that have no time and tokens")
    command.add_argument("--save-baseline", action="store_true", help="compare later runs with this one")
    add(evals, "agent", eval_agent, "agent answers and tool use").add_argument("ids", nargs="*")
    add(evals, "anomaly", eval_anomaly, "anomaly detectors")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Manual text holds characters such as Ω that a Windows console code page may not have
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    return args.function(args)
