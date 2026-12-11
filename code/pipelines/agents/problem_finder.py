import re
from typing import Dict, List

from .base import BaseAgent


class ProblemFinder(BaseAgent):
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

    def run(self, context: Dict) -> Dict:
        if(context["content"] != None):

            responses = ""
            
            for section in context["content"]:
                self.reset()
                responses += (section.key() + ": " + self._chat(user_prompt=self._identify_prolem_form_sections(section)) )
                #self.generated = True
            
            self.reset()

            response = self._chat(user_prompt=self._find_problem_from_list(responses))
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

    def _identify_prolem_form_sections(self, section) -> str:
        # Intro
        prompt = (
            "You are going to find a research problem by reading each section in a research paper. "
            "This will be based on the full text of the target paper, that you will read in instalments in order to better identify the main problem the paper wants to adress"
        )
        # Understanding
        prompt += (
            "Understanding of the target paper is essential: \n"
            "- The target paper is the primary research study you aim to enhance or build upon through future research, serving as the central source and focus for identifying and developing the specific research problem. \n"
        )
        # Approach
        prompt += (
            "Your approach should be systematic: \n"
            "- Start by thoroughly reading the assigned section.\n"
            "- Find out whether this section contains a clear explaination of the problem that the paper tries to address.\n"
            "- If the paper in question tries to tackle more than one problem, then you should try to identify as many as you can.\n"
            "- Then if the section contains an explaination of the problem that the paper tries to tackle, try to explain the problem you identified otherwise just say that the section you analized does not contain any problem.\n"
           )
        # Materials
        prompt += (
            "I am going to provide first the title of the section and then the content of the section from the target paper as follows: \n\n"
            + section.key() + "\n" + section.value()
        )
        return prompt

    def _find_problem_from_list(self, sections:str) -> str:

        prompt = (
            "Now you are going to read a list of summarized sections from a scientific paper.\n"
            "You must read them all very carefully and from them you must find and describe the main problem that the paper tries to adress.\n"
            "In case the paper is a collection of different papers that all have a similar overarching topic, you just need to find that topic.\n"
            "The list of sections is reported below, each section comes with the title that the authors used "
        )

        prompt += sections

        prompt += (
            "\nAfter having analyzed all the sections in the paper and having detected the main problem the article tries to tackle, you must explain it.\n"
            "In order to explain it you must try to use all the information provided in the article, not just the section that contains the problem.\n"
            "Try to explain the problem staying as close to the article as you can, use only the terms used in the scientific paper.\n"
            "Usually most papers include an explaination of the problem they intend to tackle, if you are able to find it you should use the one provided by the article.\n"
            "The explaination of the problem will be considered the problem's Rationale, or simply Rationale.\n"
            "Then, following your review of the above content, please proceed to write ypur answer in the format of \ntarget_Problem: \ntarget_Problem_Rationale: \n"
        )
        # note: the original pipeline uses also ratings if the paper has already been generated and so thaere are already some initial ratings
        return prompt

    def parse_output(self, text: str) -> Dict[str, str]:
        match = re.search(r"target_Problem:\s*(.*?)\s*target_Problem_Rationale:\s*(.*)", text, re.DOTALL)
        return (
            {'target_problem': match.group(1).strip(), 'target_problem_rationale': match.group(2).strip()}
            if match else {'target_problem': None, 'target_problem_rationale': None}
        )
