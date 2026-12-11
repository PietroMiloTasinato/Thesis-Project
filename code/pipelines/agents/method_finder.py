import re
from typing import Dict, List

from .base import BaseAgent


class MethodFinder(BaseAgent):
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
            
            for section in context["content"]:
                self.reset()
                responses += (section.key() + ": " + self._chat(user_prompt=self._identify_method_from_sections(section, problem)) )
                #self.generated = True
            
            self.reset()

            response = self._chat(user_prompt=self._find_method_from_list(responses, problem))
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


    def _identify_method_from_sections(self, section, problem: str) -> str:
        # Intro
        prompt = (
            "You are going to find a scientific method by reading each section in a research paper. "
            "This will be based on the full text of the target paper, that you will read in instalments in order to better identify the main method the paper uses to address its problem.\n"
        )
        # Understanding
        prompt += (
            "Understanding of the target paper is essential: \n"
            "- The target paper is the primary research study you aim to enhance or build upon through future research, serving as the central source and focus for identifying and developing the specific scientific method.\n"
            "- The problem that the paper tries to address is the following: " + problem + "\n"
        )
        # Approach
        prompt += (
            "Your approach should be systematic: \n"
            "- Start by thoroughly reading the assigned section.\n"
            "- Find out whether this section contains a clear explanation of the method that the paper uses to address the problem.\n"
            "- If the paper in question uses more than one method, then you should try to identify as many as you can.\n"
            "- Then if the section contains an explanation of the method, try to explain the method you identified, otherwise just say that the section you analyzed does not contain any method.\n"
        )
        # Materials
        prompt += (
            "I am going to provide first the title of the section and then the content of the section from the target paper as follows: \n\n"
            + section.key() + "\n" + section.value()
        )
        return prompt
 
    def _find_method_from_list(self, sections: str, problem: str) -> str:
        prompt = (
            "Now you are going to read a list of summarized sections from a scientific paper.\n"
            "You must read them all very carefully and from them you must find and describe the main method that the paper uses to address the following problem: " + problem + "\n"
            "In case the paper is a collection of different papers that all have a similar overarching topic, you just need to find the method they have in common.\n"
            "The list of sections is reported below, each section comes with the title that the authors used.\n\n"
        )
 
        prompt += sections
 
        prompt += (
            "\nAfter having analyzed all the sections in the paper and having detected the main method the article uses, you must explain it.\n"
            "In order to explain it you must try to use all the information provided in the article, not just the section that contains the method.\n"
            "Try to explain the method staying as close to the article as you can, use only the terms used in the scientific paper.\n"
            "Usually most papers include an explanation of the method they propose, if you are able to find it you should use the one provided by the article.\n"
            "The explanation of the method will be considered the method's Rationale, or simply Rationale.\n"
            "Then, following your review of the above content, please proceed to write your answer in the format of \ntarget_Method: \ntarget_Method_Rationale: \n"
        )
        return prompt
    
    def parse_output(self, text: str) -> Dict[str, str]:
        match = re.search(r"target_Method:\s*(.*?)\s*target_Method_Rationale:\s*(.*)", text, re.DOTALL)
        return (
            {'target_method': match.group(1).strip(), 'target_method_rationale': match.group(2).strip()}
            if match else {'target_method': None, 'target_method_rationale': None}
        )
