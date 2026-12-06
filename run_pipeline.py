from analysis.pipeline import run_pipeline

if __name__ == "__main__":
    result = run_pipeline()
    print(f"Analyzed {result['token_count']} token observations across {result['sequence_count']} sequences.")
    print("Static graphs:", ", ".join(result['graph_files']))
    print("Animations:", ", ".join(result['animation_files']))
