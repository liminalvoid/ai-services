from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).parent
notebook_path = root / "lab3.ipynb"
notebook = nbformat.read(notebook_path, as_version=4)
client = NotebookClient(
    notebook,
    timeout=1800,
    kernel_name="python3",
    resources={"metadata": {"path": str(root)}},
)
client.execute()
nbformat.write(notebook, notebook_path)
print(f"Executed and saved {notebook_path}")
