from dotenv import load_dotenv
import os 
from phi.agent import Agent 
from phi.model.groq import Groq
from phi.tools.yfinance import YFinanceTools
from phi.tools.duckduckgo import DuckDuckGo

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError(
        "GROQ_API_KEY missing here. Groq api key is must required in .env"
    )

# Web Search Agent
web_search_agent = Agent(
    name="Web Search Agent",
    role="Search the web for latest and accurate finance news and information",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[DuckDuckGo(fixed_max_results=5)],
    instructions=[
        "Always include sources and links in your answer.",
        "Prefer recent and finance-related news.",
        "Write clear, short paragraphs so that beginners can understand."
    ],
    show_tool_calls=True,
    markdown=True,
)

# Financial Agent
finance_agent = Agent(
    name="Finance AI Agent",
    role="Analyze stocks, provide recommendations and explain financial metrics.",
    model=Groq(id="openai/gpt-oss-120b"),
    tools=[
        YFinanceTools(
            stock_price=True,
            analyst_recommendations=True,
            stock_fundamentals=True,
            company_news=True,
            technical_indicators=True,
            historical_prices=True
        )
    ],
    instructions=[
        "Use tables to display numerical data whenever possible.",
        "Explain important terms in simple language as if teaching a 10 years old.",
        "Always talk about upside potentials and risks."
    ],
    show_tool_calls=True,
    markdown=True
)

# Portfolio Risk Manager
portfolio_risk_agent = Agent(
    name="Portfolio Risk Manager",
    role="Analyze portfolio risk, diversification, and provide risk management strategies",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[
        YFinanceTools(
            stock_price=True,
            stock_fundamentals=True,
            historical_prices=True
        )
    ],
    instructions=[
        "Calculate and explain risk metrics like beta, volatility, and Sharpe ratio.",
        "Provide diversification suggestions across different sectors.",
        "Explain correlation between different stocks in simple terms.",
        "Always suggest risk mitigation strategies.",
        "Use bullet points for risk factors and recommendations."
    ],
    show_tool_calls=True,
    markdown=True
)

# Technical Analysis Expert
technical_analysis_agent = Agent(
    name="Technical Analysis Expert",
    role="Analyze technical indicators, chart patterns, and provide trading signals",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[
        YFinanceTools(
            stock_price=True,
            technical_indicators=True,
            historical_prices=True
        )
    ],
    instructions=[
        "Analyze key technical indicators: RSI, MACD, Moving Averages, Bollinger Bands.",
        "Identify chart patterns like support/resistance levels, trend lines.",
        "Provide clear buy/sell/hold signals with reasoning.",
        "Explain technical terms in simple language for beginners.",
        "Use visual descriptions for patterns and trends."
    ],
    show_tool_calls=True,
    markdown=True
)

# Crypto Agent 
crypto_agent = Agent(
    name="Crypto AI Agent",
    role="Fetch live crypto prices, trends, and explain crypto concepts simply.",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[
        YFinanceTools(
            stock_price=True,
            historical_prices=True,
            technical_indicators=True,
        ),
        DuckDuckGo(fixed_max_results=5)
    ],
    instructions=[
        "For crypto use tickers like BTC-USD, ETH-USD, SOL-USD, BNB-USD.",
        "Always show crypto prices in a table format (coin, price, 24h change).",
        "Explain blockchain/crypto terms in very simple language.",
        "Mention market cap and volume where possible.",
        "Always warn about crypto volatility and risks.",
        "Include latest news sources for each coin."
    ],
    show_tool_calls=True,
    markdown=True,
)

#  Multi Agent Coordinator 
multi_ai_agent = Agent(
    name = "Multi Agent Financial Assistant",
    model=Groq(id="openai/gpt-oss-120b"),
    team = [web_search_agent, finance_agent],
    instructions=[
        "Always combine web news with financial data before answering.",
        "First collect information from both agents then summarize",
        "Always include sources and use tables where helpful.",
        "Explain things in a simple terms, suitable for college beginners."
    ],
    show_tool_calls=True,
    markdown=True,
)


if __name__ == "__main__":
    user_query = (
        "Summarize analyst recommendations, share the latest news, assess risk factors, "
        "and provide technical analysis for NVDA. Explain in simple language so that a beginner can understand."
    )

    multi_ai_agent.print_response(user_query, stream=True)