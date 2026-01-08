# run_experiment.py
from main import ResearchAssistant

if __name__ == "__main__":
    ra = ResearchAssistant()
    print("Quick-run Research Experiment\n")
    question = input("Enter your research question: ")
    ra.conduct_experiment(question)
