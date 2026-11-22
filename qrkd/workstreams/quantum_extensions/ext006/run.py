from common import parser
from prepare import prepare
from train import train
from analyze import analyze

if __name__=="__main__":
    args=parser().parse_args()
    {"prepare":prepare,"train":train,"analyze":analyze}[args.phase](args)
