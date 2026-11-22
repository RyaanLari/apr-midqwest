import argparse

from common import *
from decide import decision,frontier,read
from evaluate import holdout


def verify_lock(out,lock):
    recorded=read(out/"decision.json")
    if recorded!=decision(out) or sha256(out/"decision.json")!=lock:
        raise ValueError("Current validation inputs or sealed decision changed")


def late(args):
    if not args.lock:
        raise ValueError("Supply the saved SHA-256 from the separate completed decision phase")
    verify_lock(args.out,args.lock)
    save(args.out/"late-access.json",dict(**identity(),decision_sha256=args.lock))
    holdout(args,True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("train","validate","lock","late","costs"))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--banks",type=Path,default=Path(r"C:\Users\Ryaan\Desktop\qrkd\artifacts"))
    parser.add_argument("--lock")
    args=parser.parse_args()
    if args.phase=="train":
        train(args)
    elif args.phase=="validate":
        holdout(args)
    elif args.phase=="lock":
        save(args.out/"decision.json",decision(args.out))
        print(sha256(args.out/"decision.json"))
    elif args.phase=="late":
        late(args)
    else:
        save(args.out/"frontier.json",frontier(args.out))


if __name__=="__main__":
    main()
