import argparse
from tqdm import tqdm
from pathlib import Path
from utils import data_io, inspire, jutil, latex_reader #s2
from knowledge.store import KnowledgeStore
#from models.openai import OpenAIClient
from models.CustomAgent import OllamaClient, HOST
from pipelines.research_pipeline import ResearchPipeline
from pipelines.review_pipeline import ReviewPipeline
from pipelines.research_and_Review_Pipeline import R2Pipeline

def fetch_resources(paper: dict, knowledge_store):
    references = inspire.get_relevant_references(paper)
    entities = []
    if isinstance(knowledge_store, KnowledgeStore):
        entities = knowledge_store.get_relevant_entities(
        [paper['arxivId']] + [reference['arxivId'] for reference in references]
        )
    
    return references, entities


def review_and_research_run(paper_ids: list, client: OllamaClient):

    papers = inspire.filter_papers(
                inspire.get_papers(paper_ids),
                categories=['title', 'abstract']
            )

    results = []
    counter = 0

    for paper in tqdm(papers):
        print()

        id = paper_ids[counter]
        context = {'paper': {key: paper.get(key) for key in ('title', 'abstract')}}

        content = {}

        try:
            content = latex_reader.parse_paper(f"./Local_papers/{id}/main.tex")
            print("PAPERS | USING LATEX")
        except:
            
            if list(Path("./Local_papers").rglob(f"p{id}.json")) == []:
                jutil.pdf_to_json(f"./Local_papers/p{id}.pdf", f"./Local_papers/p{id}.json")
            context = jutil.json_to_sections(f"./Local_papers/p{id}.json")
            print("PAPERS | USING PDF")

        context.update(content =content)

        references, entities = fetch_resources(paper, None)
        context.update(references=references, entities=entities)

        print("RESEARCH PIPELINE | LAUNCH")
        
        try:
            pipeline = R2Pipeline(api_client=client)
            context = pipeline.run(context)
            results.append(context)
            data_io.save_result('./results/ideas.jsonl', context)
        
        except Exception as e: print(e)
        
        counter += 1

    return results



def run(paper_ids: list, knowledge_store: KnowledgeStore, client: OllamaClient):
    
    print("PAPERS | SETTING UP PAPERS")

    papers = inspire.filter_papers(
        inspire.get_papers(paper_ids),
        categories=['title', 'abstract', 'embedding']
    )

    results = []

    print("PAPERS | FINSCED SETTING UP PAPERS")

    for paper in tqdm(papers):
        
        context = {'paper': {key: paper.get(key) for key in ('title', 'abstract')}}

        references, entities = fetch_resources(paper, knowledge_store)
        context.update(references=references, entities=entities)

        print("RESEARCH PIPELINE | LAUNCH")

        research_pipeline = ResearchPipeline(api_client=client)
        context = research_pipeline.run(context)

        results.append(context)
        data_io.save_result('./results/ideas.jsonl', context)

    return results


def reviewer_run(papers_file : list, client: OllamaClient):
    
    results = []
    
    #print("PAPERS | FINSCED SETTING UP PAPERS")

    for paper_entry in tqdm(papers_file):
        
        jutil.pdf_to_json("./Local_papers/p{paper_entry}.pdf", "./Local_papers/p{paper_entry}.json")
        context = jutil.json_to_sections(f"./Local_papers/p{paper_entry}.json")
        
        #context = {'paper': {key: paper.get(key) for key in ('title', 'abstract')}}
        
        #references, entities = fetch_resources(paper, knowledge_store)
        #context.update(references=references, entities=entities)

        print("REVIEW PIPELINE | LAUNCH")

        review_pipeline = ReviewPipeline(api_client=client)
        context = review_pipeline.run(context)

        results.append(context)
        data_io.save_result('./results/ideas.jsonl', context)
    
    return results

if __name__ == "__main__":
    print("MAIN | initializing")
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--data-path', '-d', default='./data/papers.jsonl')
    argparser.add_argument('--knowledge-path', '-k', default='./data/knowledge.jsonl')
    argparser.add_argument('--agent-type', '-a', default='full')
    argparser.add_argument('--local-papers', '-l', default='./Local_papers/index.txt') #./PATH/TO/INDEX/FILE.txt
    args = argparser.parse_args()
    
    if(args.agent_type == "reviewer"):
        
        paper_ids = []
        
        for line in open(args.local_papers):
            paper_ids.append(line[:-1])

        #print(paper_ids)

        client = OllamaClient(host=HOST)
        #print("MAIN | running")
        results = reviewer_run(paper_ids, client)
    
    elif(args.agent_type == "full"):
        
        paper_ids = []
                
        for line in open(args.local_papers):
            paper_ids.append(line[:-1])

        client = OllamaClient(host=HOST)
        
        results = review_and_research_run(paper_ids, client)
    
    else:
        paper_ids = data_io.load_paper_ids(args.data_path)
        knowledge_store = KnowledgeStore(args.knowledge_path)

        client = OllamaClient(host=HOST)
        #print("MAIN | running")
        results = run(paper_ids, knowledge_store, client)
