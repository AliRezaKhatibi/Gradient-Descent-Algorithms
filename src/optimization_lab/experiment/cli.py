"""Run, freeze, audit and report optimizer experiments."""
import argparse
import json
from pathlib import Path
from .protocol import load_protocol


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    run=sub.add_parser("run"); run.add_argument("protocol"); run.add_argument("--output",required=True)
    run.add_argument("--phase",choices=["tuning","final","all"],default="tuning")
    run.add_argument("--data-root",default="data"); run.add_argument("--download",action="store_true")
    a=sub.add_parser("audit"); a.add_argument("archive"); a.add_argument("--tuning-only",action="store_true")
    r=sub.add_parser("report"); r.add_argument("archive"); r.add_argument("--output",required=True); r.add_argument("--reference")
    f=sub.add_parser("profile"); f.add_argument("archives",nargs="+"); f.add_argument("--output",required=True)
    n=sub.add_parser("numeric"); n.add_argument("protocol"); n.add_argument("--output",required=True)
    args=p.parse_args()
    if args.cmd=="run":
        from .workloads import get_workload
        from .archive import execute
        protocol=load_protocol(args.protocol)
        w=get_workload(protocol.workload,protocol.split_seed,args.data_root,args.download)
        chosen=execute(args.output,protocol,w,args.phase)
        result={"selected":[c.trial for c in chosen],"archive":args.output}
    elif args.cmd=="audit":
        from .audit import audit_archive
        result=audit_archive(args.archive,not args.tuning_only)
    elif args.cmd=="report":
        from .report import report
        result=report(args.archive,args.output,args.reference)["summary"]
    elif args.cmd=="profile":
        from .report import performance_profile
        result=performance_profile(args.archives)
        Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    else:
        from .numeric import numeric_campaign
        campaign=numeric_campaign(json.loads(Path(args.protocol).read_text()),args.output)
        result={"runs":len(campaign["rows"]),"protocol":campaign["protocol"]}
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__": main()
