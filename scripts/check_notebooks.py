"""Validate and execute the teaching notebooks in an isolated kernel."""
from pathlib import Path
import argparse
import sys
import nbformat
from nbclient import NotebookClient


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--direct",action="store_true",help="execute Python cells without a kernel (restricted environments)")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root))
    notebooks=sorted((root/"notebooks").glob("*.ipynb"))+[root/"p_t_4.ipynb"]
    for p in notebooks:
        n=nbformat.read(p,as_version=4)
        nbformat.validate(n)
        if args.direct:
            ns={"__name__":"__main__"}
            for i,cell in enumerate(n.cells):
                if cell.cell_type=="code":
                    exec(compile(cell.source,f"{p.name}:{i}","exec"),ns)
        else:
            NotebookClient(n,timeout=120,kernel_name="python3",resources={"metadata":{"path":str(root)}}).execute()
        print("PASS",p.name,flush=True)


if __name__=="__main__":
    main()
