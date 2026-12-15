#!python3.14
from aaia1_final.experiments.eval import eval_model
from aaia1_final.experiments.train_valid import train_and_valid_model


def main():
    train_and_valid_model()
    eval_model()


if __name__ == "__main__":
    main()
