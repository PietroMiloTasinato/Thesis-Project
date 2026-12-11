import re
from typing import Dict, List

from .base import BaseAgent


class ExperimentFinder(BaseAgent):
    def __init__(self, api_client=None):
        super().__init__(api_client)
        self.system_prompt = (
            "You are an AI assistant whose primary goal is to identify key scientific problems "
            "based on existing scientific literature, in order to aid researchers in discovering novel and significant "
            "research opportunities that can advance the field."
        )
        self.messages: List[Dict[str, str]] = [
            {'role': 'system', 'content': self.system_prompt}
        ]

    def reset(self):
        self.messages = [{'role': 'system', 'content': self.system_prompt}]

    def run(self, context: Dict) -> Dict[str, str]:
        if(context["content"] != None):
        
            responses = ""
            problem = context["target_problem"]
            method = context["target_method"]
            
            for section in context["content"]:
                self.reset()
                responses += (section.key() + ": " + self._chat(user_prompt=self._identify_experiment_from_sections(section, problem= problem, method=method)) )
                #self.generated = True
            
            self.reset()

            response = self._chat(user_prompt=self._find_experiment_from_list(responses, method= method, problem= problem))
            return self.parse_output(response)
    
        else: 

            # maybe throw an Exception?
            print("error with context dictionary: null dictionary")
            return {}

    def _chat(self, user_prompt: str) -> str:
        self.messages.append({'role': 'user', 'content': user_prompt})
        assistant_reply = self.call(messages=self.messages)
        self.messages.append({'role': 'assistant', 'content': assistant_reply})
        return assistant_reply


     
    def _identify_experiment_from_sections(self, section, method: str, problem: str) -> str:
        # Intro
        prompt = (
            "You are going to find an experiment by reading each section in a research paper. "
            "This will be based on the full text of the target paper, that you will read in instalments in order to better identify the main experiment the paper uses to validate its method.\n"
        )
        # Understanding
        prompt += (
            "Understanding of the target paper is essential: \n"
            "- The target paper is the primary research study you aim to enhance or build upon through future research, serving as the central source and focus for identifying and developing the specific experiment.\n"
            "- The problem that the paper adresses is the following: " + problem + "\n"
            "- The method that the paper proposes is the following: " + method + "\n"
        )
        # Approach
        prompt += (
            "Your approach should be systematic: \n"
            "- Start by thoroughly reading the assigned section.\n"
            "- Find out whether this section contains a clear explanation of an experiment that validates the method, such as its datasets, baselines, metrics or procedure.\n"
            "- If the paper in question uses more than one experiment, then you should try to identify as many as you can.\n"
            "- Then if the section contains an explanation of an experiment, try to explain the experiment you identified, otherwise just say that the section you analyzed does not contain any experiment.\n"
        )
        # Materials
        prompt += (
            "I am going to provide first the title of the section and then the content of the section from the target paper as follows: \n\n"
            + section.key() + "\n" + section.value()
        )
        return prompt
 
    def _find_experiment_from_list(self, sections: str, method: str, problem: str) -> str:
        prompt = (
            "Now you are going to read a list of summarized sections from a scientific paper.\n"
            "You must read them all very carefully and from them you must find and describe the main experiment that the paper uses to validate the following method: " + method + " used to solve thefollowing problem: " + problem +" \n"
            "In case the paper is a collection of different papers that all have a similar overarching topic, you just need to find the kind of experiment they have in common.\n"
            "The list of sections is reported below, each section comes with the title that the authors used.\n\n"
        )
 
        prompt += sections
 
        prompt += (
            "\nAfter having analyzed all the sections in the paper and having detected the main experiment the article uses, you must explain it.\n"
            "In order to explain it you must try to use all the information provided in the article, not just the section that contains the experiment.\n"
            "Try to explain the experiment staying as close to the article as you can, use only the terms used in the scientific paper.\n"
            "Usually most papers include an explanation of the experiments they ran, if you are able to find it you should use the one provided by the article.\n"
            "The explanation of the experiment will be considered the experiment's Rationale, or simply Rationale.\n"
            "Then, following your review of the above content, please proceed to write your answer in the format of \ntarget_Experiment: \ntarget_Experiment_Rationale: \n"
        )
        return prompt
 
    def parse_output(self, text: str) -> Dict[str, str]:
        match = re.search(r"target_Experiment:\s*(.*?)\s*target_Experiment_Rationale:\s*(.*)", text, re.DOTALL)
        return (
            {'target_experiment': match.group(1).strip(), 'target_experiment_rationale': match.group(2).strip()}
            if match else {'target_experiment': None, 'target_experiment_rationale': None}
        )
