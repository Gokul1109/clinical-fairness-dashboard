import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from workflows.pipeline_workflow import run

if __name__ == "__main__":
    run()