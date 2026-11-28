"""Entry point:  from predict import predict ;  predict(resume_text, job_description_text) -> dict"""
from src.inference import predict  # noqa: F401

if __name__ == "__main__":
    import json, sys
    if len(sys.argv) == 3:
        print(json.dumps(predict(open(sys.argv[1]).read(), open(sys.argv[2]).read()), indent=2))
    else:
        print("usage: python predict.py resume.txt jd.txt")
