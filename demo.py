from main import parse, train, report
from src.GATSD.model import GATSD
import torch

if __name__=="__main__":
    # os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    args = parse(print_help=True)
    train(args, GATSD)
    # report("runs")
