"""One row per setting at zero support, with unrounded estimates in summary.tsv."""
from .inputs import OUT, read
from .score import write


def main():
    tests = {r["id"]: r for r in read(OUT / "permutation.tsv", "\t")}
    out = []
    for r in read(OUT / "summary.tsv", "\t"):
        if r["stage"] != "zero":
            continue
        row = {k:r[k] for k in ["id", "source", "model", "setting", "n"]}
        row["eligible_n"] = r["match_model_n"]
        for key in ("energy","wmse","match"):
            for m in ("model","shifted","gain_vs_shifted"):
                for suffix in ("","_sd"):
                    k = key + "_" + m + suffix
                    val = r[k]
                    row[k] = round(float(val), 6) if val else None
        row["p_holm"] = tests.get(r["id"], {}).get("holm")
        out.append(row)
    assert len(out) == 23 and len(tests) == 21
    write("zero_support", out)


if __name__ == "__main__":
    main()
