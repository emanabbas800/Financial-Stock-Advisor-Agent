from phi.playground import Playground, serve_playground_app, PlaygroundSettings
from financial_agent import web_search_agent, finance_agent, portfolio_risk_agent, technical_analysis_agent, crypto_agent, multi_ai_agent

app = Playground(

    agents=[web_search_agent, finance_agent, portfolio_risk_agent, technical_analysis_agent, crypto_agent, multi_ai_agent],
    settings=PlaygroundSettings(
        title="Financial Agentic AI Playground"),
       
).get_app()


if __name__ == "__main__":
    serve_playground_app("playground:app", reload=True)


# Terminal 
# pthon playground.py
# phi auth