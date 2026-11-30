"""Convert the percent-format scripts (# %% / # %% [markdown]) into .ipynb notebooks.

Usage: python build_notebooks.py <src.py> <out.ipynb>
"""
import sys
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell


def py_to_notebook(src_path):
    cells, mode, buf = [], None, []

    def flush():
        if mode is None:
            return
        text = "\n".join(buf).strip("\n")
        if not text:
            return
        if mode == "md":
            # strip the leading "# " comment marker of each markdown line
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.split("\n")]
            cells.append(new_markdown_cell("\n".join(lines)))
        else:
            cells.append(new_code_cell(text))

    with open(src_path, encoding="utf-8") as f:
        for line in f.read().split("\n"):
            if line.startswith("# %%"):
                flush()
                mode = "md" if "[markdown]" in line else "code"
                buf = []
            else:
                buf.append(line)
    flush()
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


if __name__ == "__main__":
    nbformat.write(py_to_notebook(sys.argv[1]), sys.argv[2])
    print("written", sys.argv[2])
