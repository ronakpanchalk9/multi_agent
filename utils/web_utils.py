from langchain_community.tools import DuckDuckGoSearchResults, DuckDuckGoSearchRun

def fetch_web_results(query:str) -> str:
    search= DuckDuckGoSearchRun()
    result= search.invoke(query)
    return result


if __name__ == '__main__':
    query= 'top 3 data engineering jobs today, for under 3 years in India'
    output = fetch_web_results(query)
    print(output)