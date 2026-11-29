"""Generate neutral reproducible experiment tutorials."""
from pathlib import Path
import nbformat as nb

LESSONS=[
("31_experiment_protocol","Frozen experiment workflow","A small CPU smoke test demonstrates tuning, freeze, final evaluation and audit.",
"""import importlib.util
if importlib.util.find_spec('torch'):
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from optimization_lab.experiment.protocol import load_protocol
    from optimization_lab.experiment.workloads import get_workload
    from optimization_lab.experiment.archive import execute
    from optimization_lab.experiment.audit import audit_archive
    from optimization_lab.experiment.report import report
    p=load_protocol('protocols/cpu_smoke.json')
    w=get_workload(p.workload,p.split_seed)
    with TemporaryDirectory() as tmp:
        archive=Path(tmp)/'archive'
        execute(archive,p,w,'tuning')
        assert audit_archive(archive,False)['status']=='TUNING_PASS'
        execute(archive,p,w,'final')
        print(audit_archive(archive))
        summary=report(archive,Path(tmp)/'report')['summary']
        assert all(not r['inference_ready'] for r in summary['paired'])
else:
    print('Install the research extra to run the training example.')
"""),
("32_paired_statistics","Paired effects and failure-aware summaries","Illustrative numbers only; paired differences, uncertainty and multiplicity are computed separately.",
"""from optimization_lab.experiment.statistics import paired_effect, holm, target_summary
a={i:float(i+1) for i in range(8)}
b={i:float(i) for i in range(8)}
print(paired_effect(a,b))
print(holm([0.01,0.04,0.03]))
rows=[dict(status='budget',target_hit={'step':10,'seconds':1.2}),dict(status='budget',target_hit=None)]
assert target_summary(rows)['reached']==1
print(target_summary(rows,wall_limit=5.))
"""),
("33_numeric_campaign","Paired numerical campaigns","Choose hyperparameters with disjoint start seeds then evaluate using the same gradient-call budget.",
"""from tempfile import TemporaryDirectory
from optimization_lab.experiment.numeric import numeric_campaign
spec=dict(cases=[dict(name='sphere',function='sphere',dimension=32,target=.1)],
    candidates=[dict(label='gd',trial='a',optimizer='gd',lr=.1),dict(label='adam',trial='a',optimizer='adam',lr=.1)],
    tuning_seeds=[1,2],evaluation_seeds=[3,4],steps=30,eval_every=5,backend='numpy')
with TemporaryDirectory() as d:
    result=numeric_campaign(spec,d)
    assert len(result['rows'])==8
    print(result['selection'])
"""),
]

SETUP="""import os,sys
if 'google.colab' in sys.modules or os.environ.get('KAGGLE_KERNEL_RUN_TYPE'):
    import subprocess
    root='/content/Gradient-Descent-Algorithms' if 'google.colab' in sys.modules else '/kaggle/working/Gradient-Descent-Algorithms'
    if not os.path.isdir(root):
        subprocess.run(['git','clone','https://github.com/AliRezaKhatibi/Gradient-Descent-Algorithms.git',root],check=True)
    os.chdir(root); sys.path.insert(0,root)
    subprocess.run([sys.executable,'-m','pip','install','-q','-e','.[research]'],check=True)
"""

def main():
    root=Path(__file__).resolve().parents[1]/"notebooks"
    for name,title,description,code in LESSONS:
        cells=[nb.v4.new_markdown_cell("# "+title+"\n\n"+description+" Run from the repository root."),
               nb.v4.new_code_cell(SETUP),nb.v4.new_code_cell(code)]
        for i,c in enumerate(cells): c.id=f"lesson-{i}"
        nb.write(nb.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}),root/(name+".ipynb"))

if __name__=="__main__": main()
