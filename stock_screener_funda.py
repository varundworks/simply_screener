"""
Indian Stock Fundamental Analysis & Multibagger Screener
========================================================
A comprehensive Python system for analyzing Indian listed companies
and identifying fundamentally strong, high-growth, undervalued businesses.

Author: Quantitative Equity Analysis System
Target: 3-5 year long-term investing
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
from scipy import stats
from sklearn.preprocessing import MinMaxScaler
import time
import os
import requests
from typing import Optional, List

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration parameters for the screener"""
    
    # File paths
    INPUT_FILE = r"C:\Users\madhu\Python\EQUITY_L.csv"
    OUTPUT_PATH = r"C:\Users\madhu\Python"
    
    # Analysis thresholds
    MIN_ROE = 15.0
    MIN_ROCE = 15.0
    MIN_REVENUE_CAGR = 12.0
    MIN_EPS_CAGR = 12.0
    MAX_PEG = 1.2
    MAX_DE_RATIO = 0.8
    MIN_INTEREST_COVERAGE = 3.0
    MIN_PROMOTER_HOLDING = 30.0
    MAX_PROMOTER_PLEDGE = 10.0
    
    # High quality compounder thresholds
    HQC_ROE = 20.0
    HQC_EPS_CAGR = 20.0
    HQC_PEG = 1.0
    
    # Scoring weights
    WEIGHTS = {
        'profitability': 0.20,
        'growth': 0.25,
        'valuation': 0.15,
        'balance_sheet': 0.15,
        'cash_flow': 0.15,
        'governance': 0.10
    }
    
    # Data retrieval
    YEARS_HISTORY = 5
    BATCH_SIZE = 10
    DELAY_BETWEEN_BATCHES = 2  # seconds
    
    # Telegram Bot Configuration
    TELEGRAM_BOT_TOKEN = "8578575230:AAEYR8-VIrT8WUrbJqDyp47rEEerOIby26o"
    TELEGRAM_CHAT_ID = None  # Will be set automatically or manually
    TELEGRAM_ENABLED = True  # Set to False to disable Telegram notifications


# ============================================================================
# DATA ACQUISITION MODULE
# ============================================================================

class DataAcquisition:
    """Handle data fetching from yfinance for Indian stocks"""
    
    @staticmethod
    def load_stock_universe(file_path):
        """Load stock symbols from CSV file"""
        try:
            df = pd.read_csv(file_path)
            print(f"✓ Loaded {len(df)} stocks from {file_path}")
            return df
        except Exception as e:
            print(f"✗ Error loading file: {e}")
            return None
    
    @staticmethod
    def fetch_stock_data(symbol, max_retries=3):
        """
        Fetch financial data for a single stock from yfinance
        Returns: dict with financial statements and info
        """
        # Add .NS suffix for NSE stocks
        ticker_symbol = f"{symbol}.NS"
        
        for attempt in range(max_retries):
            try:
                ticker = yf.Ticker(ticker_symbol)
                
                # Get financial statements
                income_stmt = ticker.financials
                balance_sheet = ticker.balance_sheet
                cash_flow = ticker.cashflow
                info = ticker.info
                
                # Check if we have valid data
                if income_stmt is None or income_stmt.empty:
                    return None
                
                return {
                    'symbol': symbol,
                    'income_statement': income_stmt,
                    'balance_sheet': balance_sheet,
                    'cash_flow': cash_flow,
                    'info': info
                }
                
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                else:
                    print(f"  ✗ Failed to fetch {symbol}: {str(e)[:50]}")
                    return None
        
        return None


# ============================================================================
# PROFITABILITY MODULE
# ============================================================================

class ProfitabilityAnalyzer:
    """Analyze profitability metrics: ROE, ROCE, margins"""
    
    @staticmethod
    def calculate_roe(income_stmt, balance_sheet):
        """Calculate Return on Equity"""
        try:
            net_income = income_stmt.loc['Net Income'].iloc[0]
            
            # Get shareholder equity (current and previous year for average)
            equity_current = balance_sheet.loc['Stockholders Equity'].iloc[0]
            equity_prev = balance_sheet.loc['Stockholders Equity'].iloc[1] if len(balance_sheet.columns) > 1 else equity_current
            
            avg_equity = (equity_current + equity_prev) / 2
            
            if avg_equity <= 0:
                return None
            
            roe = (net_income / avg_equity) * 100
            return roe
        except Exception as e:
            return None
    
    @staticmethod
    def calculate_roce(income_stmt, balance_sheet):
        """Calculate Return on Capital Employed"""
        try:
            # EBIT = Operating Income
            ebit = income_stmt.loc['EBIT'].iloc[0] if 'EBIT' in income_stmt.index else \
                   income_stmt.loc['Operating Income'].iloc[0]
            
            # Capital Employed = Total Assets - Current Liabilities
            total_assets = balance_sheet.loc['Total Assets'].iloc[0]
            current_liabilities = balance_sheet.loc['Current Liabilities'].iloc[0]
            
            capital_employed = total_assets - current_liabilities
            
            if capital_employed <= 0:
                return None
            
            roce = (ebit / capital_employed) * 100
            return roce
        except Exception as e:
            return None
    
    @staticmethod
    def calculate_margins(income_stmt):
        """Calculate operating and net margins with trend"""
        try:
            margins = []
            
            for col in income_stmt.columns:
                revenue = income_stmt.loc['Total Revenue'][col]
                operating_income = income_stmt.loc['Operating Income'][col] if 'Operating Income' in income_stmt.index else income_stmt.loc['EBIT'][col]
                net_income = income_stmt.loc['Net Income'][col]
                
                if revenue > 0:
                    operating_margin = (operating_income / revenue) * 100
                    net_margin = (net_income / revenue) * 100
                    margins.append({
                        'operating_margin': operating_margin,
                        'net_margin': net_margin
                    })
            
            if not margins:
                return None, None, None, None
            
            # Current margins
            current_op_margin = margins[0]['operating_margin']
            current_net_margin = margins[0]['net_margin']
            
            # Margin trend (positive slope = improving)
            if len(margins) >= 3:
                op_margins = [m['operating_margin'] for m in margins[:5]]
                net_margins = [m['net_margin'] for m in margins[:5]]
                
                op_trend = np.polyfit(range(len(op_margins)), op_margins, 1)[0]
                net_trend = np.polyfit(range(len(net_margins)), net_margins, 1)[0]
            else:
                op_trend = 0
                net_trend = 0
            
            return current_op_margin, current_net_margin, op_trend, net_trend
            
        except Exception as e:
            return None, None, None, None
    
    @staticmethod
    def score_profitability(roe, roce, op_margin, net_margin, op_trend, net_trend):
        """Score profitability metrics (0-100)"""
        score = 0
        max_score = 100
        
        # ROE score (40 points)
        if roe is not None:
            if roe >= 25:
                score += 40
            elif roe >= Config.MIN_ROE:
                score += 20 + (roe - Config.MIN_ROE) * 2
            elif roe >= 10:
                score += 10
        
        # ROCE score (40 points)
        if roce is not None:
            if roce >= 25:
                score += 40
            elif roce >= Config.MIN_ROCE:
                score += 20 + (roce - Config.MIN_ROCE) * 2
            elif roce >= 10:
                score += 10
        
        # Margin trend score (20 points)
        if op_trend is not None and net_trend is not None:
            if op_trend > 0 and net_trend > 0:
                score += 20
            elif op_trend > 0 or net_trend > 0:
                score += 10
        
        return min(score, max_score)


# ============================================================================
# GROWTH QUALITY MODULE
# ============================================================================

class GrowthAnalyzer:
    """Analyze growth metrics: Revenue, EPS, EBITDA CAGR"""
    
    @staticmethod
    def calculate_cagr(values):
        """Calculate CAGR from a list of values (most recent first)"""
        try:
            if len(values) < 2:
                return None
            
            # Reverse to get oldest first
            values = values[::-1]
            
            # Remove None/NaN values
            values = [v for v in values if v is not None and not np.isnan(v)]
            
            if len(values) < 2 or values[0] <= 0:
                return None
            
            start_value = values[0]
            end_value = values[-1]
            years = len(values) - 1
            
            cagr = (((end_value / start_value) ** (1 / years)) - 1) * 100
            return cagr
            
        except Exception as e:
            return None
    
    @staticmethod
    def calculate_growth_metrics(income_stmt, info):
        """Calculate revenue, EPS, and EBITDA CAGR"""
        try:
            # Revenue CAGR
            revenues = income_stmt.loc['Total Revenue'].tolist()[:5]
            revenue_cagr_5y = GrowthAnalyzer.calculate_cagr(revenues)
            revenue_cagr_3y = GrowthAnalyzer.calculate_cagr(revenues[:3])
            
            # EPS CAGR
            net_incomes = income_stmt.loc['Net Income'].tolist()[:5]
            # Approximate EPS growth from net income growth
            eps_cagr_5y = GrowthAnalyzer.calculate_cagr(net_incomes)
            eps_cagr_3y = GrowthAnalyzer.calculate_cagr(net_incomes[:3])
            
            # EBITDA CAGR
            if 'EBITDA' in income_stmt.index:
                ebitda_values = income_stmt.loc['EBITDA'].tolist()[:5]
                ebitda_cagr = GrowthAnalyzer.calculate_cagr(ebitda_values)
            else:
                ebitda_cagr = None
            
            # Consistency score
            consistency = GrowthAnalyzer.calculate_consistency(net_incomes)
            
            return {
                'revenue_cagr_3y': revenue_cagr_3y,
                'revenue_cagr_5y': revenue_cagr_5y,
                'eps_cagr_3y': eps_cagr_3y,
                'eps_cagr_5y': eps_cagr_5y,
                'ebitda_cagr': ebitda_cagr,
                'growth_consistency': consistency
            }
            
        except Exception as e:
            return None
    
    @staticmethod
    def calculate_consistency(values):
        """Calculate consistency score (% of years with positive growth)"""
        try:
            if len(values) < 2:
                return None
            
            positive_years = 0
            total_years = len(values) - 1
            
            for i in range(len(values) - 1):
                if values[i] > values[i + 1]:
                    positive_years += 1
            
            consistency = (positive_years / total_years) * 100
            return consistency
            
        except Exception as e:
            return None
    
    @staticmethod
    def score_growth(growth_metrics):
        """Score growth quality (0-100)"""
        if growth_metrics is None:
            return 0
        
        score = 0
        max_score = 100
        
        # Revenue CAGR score (30 points)
        rev_cagr = growth_metrics.get('revenue_cagr_5y')
        if rev_cagr is not None:
            if rev_cagr >= 20:
                score += 30
            elif rev_cagr >= Config.MIN_REVENUE_CAGR:
                score += 15 + (rev_cagr - Config.MIN_REVENUE_CAGR) * 1.5
            elif rev_cagr >= 8:
                score += 10
        
        # EPS CAGR score (40 points)
        eps_cagr = growth_metrics.get('eps_cagr_5y')
        if eps_cagr is not None:
            if eps_cagr >= 25:
                score += 40
            elif eps_cagr >= Config.MIN_EPS_CAGR:
                score += 20 + (eps_cagr - Config.MIN_EPS_CAGR) * 1.5
            elif eps_cagr >= 8:
                score += 10
        
        # EPS > Revenue CAGR bonus (10 points)
        if rev_cagr is not None and eps_cagr is not None:
            if eps_cagr > rev_cagr:
                score += 10
        
        # Consistency score (20 points)
        consistency = growth_metrics.get('growth_consistency')
        if consistency is not None:
            score += (consistency / 100) * 20
        
        return min(score, max_score)


# ============================================================================
# VALUATION MODULE
# ============================================================================

class ValuationAnalyzer:
    """Analyze valuation metrics: PE, PB, EV/EBITDA, PEG"""
    
    @staticmethod
    def calculate_valuation_metrics(info, growth_metrics):
        """Calculate valuation ratios"""
        try:
            pe_ratio = info.get('trailingPE')
            pb_ratio = info.get('priceToBook')
            ev_ebitda = info.get('enterpriseToEbitda')
            
            # Calculate PEG ratio
            peg_ratio = None
            if pe_ratio is not None and growth_metrics is not None:
                eps_cagr = growth_metrics.get('eps_cagr_5y')
                if eps_cagr is not None and eps_cagr > 0:
                    peg_ratio = pe_ratio / eps_cagr
            
            return {
                'pe_ratio': pe_ratio,
                'pb_ratio': pb_ratio,
                'ev_ebitda': ev_ebitda,
                'peg_ratio': peg_ratio
            }
            
        except Exception as e:
            return None
    
    @staticmethod
    def score_valuation(valuation_metrics):
        """Score valuation attractiveness (0-100)"""
        if valuation_metrics is None:
            return 0
        
        score = 0
        max_score = 100
        
        # PEG ratio score (50 points) - Most important
        peg = valuation_metrics.get('peg_ratio')
        if peg is not None and peg > 0:
            if peg <= 0.8:
                score += 50
            elif peg <= Config.MAX_PEG:
                score += 30 + (Config.MAX_PEG - peg) * 50
            elif peg <= 1.5:
                score += 15
        
        # PE ratio score (25 points)
        pe = valuation_metrics.get('pe_ratio')
        if pe is not None and pe > 0:
            if pe <= 15:
                score += 25
            elif pe <= 25:
                score += 15
            elif pe <= 35:
                score += 10
        
        # PB ratio score (25 points)
        pb = valuation_metrics.get('pb_ratio')
        if pb is not None and pb > 0:
            if pb <= 3:
                score += 25
            elif pb <= 5:
                score += 15
            elif pb <= 8:
                score += 10
        
        return min(score, max_score)


# ============================================================================
# BALANCE SHEET STRENGTH MODULE
# ============================================================================

class BalanceSheetAnalyzer:
    """Analyze balance sheet strength: D/E, Interest Coverage, Debt trend"""
    
    @staticmethod
    def calculate_debt_metrics(income_stmt, balance_sheet):
        """Calculate debt-related metrics"""
        try:
            # Debt to Equity
            total_debt = balance_sheet.loc['Total Debt'].iloc[0] if 'Total Debt' in balance_sheet.index else \
                        balance_sheet.loc['Long Term Debt'].iloc[0] if 'Long Term Debt' in balance_sheet.index else 0
            equity = balance_sheet.loc['Stockholders Equity'].iloc[0]
            
            de_ratio = (total_debt / equity) if equity > 0 else None
            
            # Interest Coverage Ratio
            ebit = income_stmt.loc['EBIT'].iloc[0] if 'EBIT' in income_stmt.index else \
                   income_stmt.loc['Operating Income'].iloc[0]
            interest_expense = income_stmt.loc['Interest Expense'].iloc[0] if 'Interest Expense' in income_stmt.index else 0
            
            if interest_expense != 0:
                interest_coverage = abs(ebit / interest_expense)
            else:
                interest_coverage = None  # No debt or negligible interest
            
            # Debt trend (5-year slope)
            debt_values = []
            for col in balance_sheet.columns[:5]:
                debt = balance_sheet.loc['Total Debt'][col] if 'Total Debt' in balance_sheet.index else \
                       balance_sheet.loc['Long Term Debt'][col] if 'Long Term Debt' in balance_sheet.index else 0
                debt_values.append(debt)
            
            if len(debt_values) >= 3:
                debt_trend = np.polyfit(range(len(debt_values)), debt_values, 1)[0]
            else:
                debt_trend = 0
            
            return {
                'de_ratio': de_ratio,
                'interest_coverage': interest_coverage,
                'debt_trend': debt_trend
            }
            
        except Exception as e:
            return None
    
    @staticmethod
    def score_balance_sheet(debt_metrics):
        """Score balance sheet strength (0-100)"""
        if debt_metrics is None:
            return 0
        
        score = 0
        max_score = 100
        
        # D/E ratio score (40 points)
        de_ratio = debt_metrics.get('de_ratio')
        if de_ratio is not None:
            if de_ratio <= 0.3:
                score += 40
            elif de_ratio <= Config.MAX_DE_RATIO:
                score += 25
            elif de_ratio <= 1.0:
                score += 15
            elif de_ratio <= 1.5:
                score += 5
        else:
            score += 40  # No debt is excellent
        
        # Interest coverage score (40 points)
        coverage = debt_metrics.get('interest_coverage')
        if coverage is not None:
            if coverage >= 10:
                score += 40
            elif coverage >= Config.MIN_INTEREST_COVERAGE:
                score += 25
            elif coverage >= 2:
                score += 15
        else:
            score += 40  # No interest expense
        
        # Debt trend score (20 points)
        trend = debt_metrics.get('debt_trend')
        if trend is not None:
            if trend < 0:  # Declining debt
                score += 20
            elif trend == 0:
                score += 15
            else:
                score += 5
        
        return min(score, max_score)


# ============================================================================
# CASH FLOW QUALITY MODULE
# ============================================================================

class CashFlowAnalyzer:
    """Analyze cash flow quality: OCF, FCF, consistency"""
    
    @staticmethod
    def calculate_cash_flow_metrics(income_stmt, cash_flow):
        """Calculate cash flow metrics"""
        try:
            # Operating Cash Flow
            ocf_values = []
            if 'Operating Cash Flow' in cash_flow.index:
                ocf_values = cash_flow.loc['Operating Cash Flow'].tolist()[:5]
            elif 'Total Cash From Operating Activities' in cash_flow.index:
                ocf_values = cash_flow.loc['Total Cash From Operating Activities'].tolist()[:5]
            
            # Free Cash Flow
            fcf_values = []
            if 'Free Cash Flow' in cash_flow.index:
                fcf_values = cash_flow.loc['Free Cash Flow'].tolist()[:5]
            else:
                # FCF = OCF - CapEx
                capex_values = cash_flow.loc['Capital Expenditures'].tolist()[:5] if 'Capital Expenditures' in cash_flow.index else [0] * 5
                fcf_values = [ocf - abs(capex) for ocf, capex in zip(ocf_values, capex_values)]
            
            # CAGRs
            ocf_cagr = GrowthAnalyzer.calculate_cagr(ocf_values)
            fcf_cagr = GrowthAnalyzer.calculate_cagr(fcf_values)
            
            # Cash flow to PAT ratio (current year)
            net_income = income_stmt.loc['Net Income'].iloc[0]
            ocf_to_pat = (ocf_values[0] / net_income) if net_income > 0 else None
            
            # FCF consistency (positive FCF years)
            fcf_positive_years = sum(1 for fcf in fcf_values if fcf > 0)
            fcf_consistency = (fcf_positive_years / len(fcf_values)) * 100
            
            return {
                'ocf_cagr': ocf_cagr,
                'fcf_cagr': fcf_cagr,
                'ocf_to_pat': ocf_to_pat,
                'fcf_consistency': fcf_consistency,
                'current_fcf': fcf_values[0] if fcf_values else None
            }
            
        except Exception as e:
            return None
    
    @staticmethod
    def score_cash_flow(cash_flow_metrics):
        """Score cash flow quality (0-100)"""
        if cash_flow_metrics is None:
            return 0
        
        score = 0
        max_score = 100
        
        # OCF/PAT ratio score (30 points)
        ocf_to_pat = cash_flow_metrics.get('ocf_to_pat')
        if ocf_to_pat is not None:
            if ocf_to_pat >= 1.2:
                score += 30
            elif ocf_to_pat >= 1.0:
                score += 25
            elif ocf_to_pat >= 0.8:
                score += 15
        
        # FCF consistency score (30 points)
        fcf_consistency = cash_flow_metrics.get('fcf_consistency')
        if fcf_consistency is not None:
            score += (fcf_consistency / 100) * 30
        
        # FCF CAGR score (25 points)
        fcf_cagr = cash_flow_metrics.get('fcf_cagr')
        if fcf_cagr is not None:
            if fcf_cagr >= 15:
                score += 25
            elif fcf_cagr >= 10:
                score += 20
            elif fcf_cagr > 0:
                score += 15
        
        # Current FCF positive (15 points)
        current_fcf = cash_flow_metrics.get('current_fcf')
        if current_fcf is not None and current_fcf > 0:
            score += 15
        
        return min(score, max_score)


# ============================================================================
# GOVERNANCE MODULE
# ============================================================================

class GovernanceAnalyzer:
    """Analyze governance metrics: Promoter holding, pledging"""
    
    @staticmethod
    def calculate_governance_metrics(info):
        """Calculate governance-related metrics"""
        try:
            # Note: yfinance may not provide all these metrics for Indian stocks
            # These would need to be supplemented with other data sources
            
            metrics = {
                'promoter_holding': None,  # Not available in yfinance
                'promoter_pledge': None,   # Not available in yfinance
                'institutional_holding': info.get('heldPercentInstitutions')
            }
            
            return metrics
            
        except Exception as e:
            return None
    
    @staticmethod
    def score_governance(governance_metrics):
        """Score governance quality (0-100)"""
        if governance_metrics is None:
            return 50  # Neutral score if data unavailable
        
        score = 50  # Base score
        max_score = 100
        
        # Institutional holding as proxy (when promoter data unavailable)
        inst_holding = governance_metrics.get('institutional_holding')
        if inst_holding is not None:
            if inst_holding >= 0.3:  # 30%+
                score += 30
            elif inst_holding >= 0.2:
                score += 20
            elif inst_holding >= 0.1:
                score += 10
        
        return min(score, max_score)


# ============================================================================
# COMPOSITE SCORING & CLASSIFICATION
# ============================================================================

class StockClassifier:
    """Classify stocks and calculate composite scores"""
    
    @staticmethod
    def calculate_composite_score(scores):
        """Calculate weighted composite score"""
        composite = (
            scores['profitability_score'] * Config.WEIGHTS['profitability'] +
            scores['growth_score'] * Config.WEIGHTS['growth'] +
            scores['valuation_score'] * Config.WEIGHTS['valuation'] +
            scores['balance_sheet_score'] * Config.WEIGHTS['balance_sheet'] +
            scores['cash_flow_score'] * Config.WEIGHTS['cash_flow'] +
            scores['governance_score'] * Config.WEIGHTS['governance']
        )
        return composite
    
    @staticmethod
    def classify_stock(metrics, scores):
        """Classify stock as HQC, Emerging Multibagger, or Cyclical"""
        
        # High Quality Compounder criteria
        is_hqc = (
            metrics.get('roce', 0) >= Config.HQC_ROE and
            metrics.get('eps_cagr_5y', 0) >= Config.HQC_EPS_CAGR and
            metrics.get('peg_ratio', 999) <= Config.HQC_PEG and
            metrics.get('de_ratio', 999) <= Config.MAX_DE_RATIO and
            metrics.get('current_fcf', 0) > 0 and
            metrics.get('fcf_cagr', 0) > 0
        )
        
        if is_hqc:
            return 'High Quality Compounder'
        
        # Emerging Multibagger criteria
        is_multibagger = (
            metrics.get('roce', 0) >= 15 and
            metrics.get('eps_cagr_5y', 0) >= 18 and
            metrics.get('revenue_cagr_5y', 0) >= 15 and
            metrics.get('peg_ratio', 999) <= 1.2 and
            scores.get('composite_score', 0) >= 65
        )
        
        if is_multibagger:
            return 'Emerging Multibagger'
        
        # Check for cyclical characteristics or quality issues
        if (
            scores.get('composite_score', 0) < 50 or
            metrics.get('de_ratio', 0) > 1.5 or
            metrics.get('growth_consistency', 0) < 60
        ):
            return 'Cyclical / Avoid'
        
        return 'Monitor'
    
    @staticmethod
    def generate_risk_flags(metrics):
        """Generate risk flags for the stock"""
        flags = []
        
        if metrics.get('de_ratio', 0) > Config.MAX_DE_RATIO:
            flags.append('HIGH_DEBT')
        
        if metrics.get('interest_coverage', 999) < Config.MIN_INTEREST_COVERAGE:
            flags.append('LOW_INTEREST_COVERAGE')
        
        if metrics.get('peg_ratio', 0) > 2:
            flags.append('OVERVALUED')
        
        if metrics.get('growth_consistency', 100) < 60:
            flags.append('INCONSISTENT_GROWTH')
        
        if metrics.get('ocf_to_pat', 1) < 0.7:
            flags.append('POOR_CASH_CONVERSION')
        
        if metrics.get('roe', 999) < 10:
            flags.append('LOW_PROFITABILITY')
        
        return ', '.join(flags) if flags else 'NONE'


# ============================================================================
# TELEGRAM BOT INTEGRATION
# ============================================================================

class TelegramBot:
    """Handle Telegram bot operations for sending files and messages"""
    
    def __init__(self, bot_token: str, chat_id: Optional[str] = None):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.api_base_url = f"https://api.telegram.org/bot{bot_token}"
        
    def get_updates(self):
        """Get recent updates from the bot (to find chat_id)"""
        try:
            url = f"{self.api_base_url}/getUpdates"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"  ✗ Error getting Telegram updates: {e}")
            return None
    
    def get_chat_id(self):
        """Extract chat_id from recent messages"""
        if self.chat_id:
            return self.chat_id
        
        updates = self.get_updates()
        if updates and updates.get('ok'):
            results = updates.get('result', [])
            if results:
                # Get the most recent message chat_id
                for update in reversed(results):
                    if 'message' in update:
                        chat_id = update['message']['chat']['id']
                        print(f"  ✓ Found chat_id: {chat_id}")
                        self.chat_id = str(chat_id)
                        return self.chat_id
        
        print("  ⚠ Could not automatically find chat_id. Please send a message to your bot first.")
        return None
    
    def send_message(self, text: str) -> bool:
        """Send a text message to Telegram"""
        if not self.chat_id:
            if not self.get_chat_id():
                return False
        
        try:
            url = f"{self.api_base_url}/sendMessage"
            payload = {
                'chat_id': self.chat_id,
                'text': text,
                'parse_mode': 'HTML'
            }
            response = requests.post(url, json=payload, timeout=30)
            response.raise_for_status()
            return True
        except Exception as e:
            print(f"  ✗ Error sending Telegram message: {e}")
            return False
    
    def send_document(self, file_path: str, caption: str = "") -> bool:
        """Send a document/file to Telegram"""
        if not self.chat_id:
            if not self.get_chat_id():
                return False
        
        if not os.path.exists(file_path):
            print(f"  ✗ File not found: {file_path}")
            return False
        
        try:
            url = f"{self.api_base_url}/sendDocument"
            
            with open(file_path, 'rb') as file:
                files = {'document': (os.path.basename(file_path), file)}
                data = {
                    'chat_id': self.chat_id,
                    'caption': caption[:1024] if caption else ""  # Telegram limit is 1024 chars
                }
                response = requests.post(url, files=files, data=data, timeout=60)
                response.raise_for_status()
            
            return True
        except Exception as e:
            print(f"  ✗ Error sending file {os.path.basename(file_path)}: {e}")
            return False
    
    def send_multiple_files(self, file_paths: List[str], message: str = "") -> dict:
        """Send multiple files to Telegram"""
        results = {
            'total': len(file_paths),
            'successful': 0,
            'failed': 0,
            'files': []
        }
        
        # Send initial message if provided
        if message:
            self.send_message(message)
            time.sleep(1)  # Small delay between messages
        
        # Send each file
        for file_path in file_paths:
            if os.path.exists(file_path):
                filename = os.path.basename(file_path)
                caption = f"📊 {filename}"
                
                if self.send_document(file_path, caption):
                    results['successful'] += 1
                    results['files'].append({'file': filename, 'status': 'sent'})
                else:
                    results['failed'] += 1
                    results['files'].append({'file': filename, 'status': 'failed'})
                
                time.sleep(1)  # Small delay between file uploads
            else:
                results['failed'] += 1
                results['files'].append({'file': file_path, 'status': 'not_found'})
        
        return results


# ============================================================================
# MAIN ORCHESTRATOR
# ============================================================================

class StockScreener:
    """Main orchestrator for the stock screening system"""
    
    def __init__(self, config=Config):
        self.config = config
        self.results = []
        
    def analyze_stock(self, symbol, stock_data):
        """Analyze a single stock comprehensively"""
        try:
            income_stmt = stock_data['income_statement']
            balance_sheet = stock_data['balance_sheet']
            cash_flow = stock_data['cash_flow']
            info = stock_data['info']
            
            # Initialize metrics dictionary
            metrics = {'symbol': symbol}
            scores = {}
            
            # 1. Profitability Analysis
            roe = ProfitabilityAnalyzer.calculate_roe(income_stmt, balance_sheet)
            roce = ProfitabilityAnalyzer.calculate_roce(income_stmt, balance_sheet)
            op_margin, net_margin, op_trend, net_trend = ProfitabilityAnalyzer.calculate_margins(income_stmt)
            
            metrics.update({
                'roe': roe,
                'roce': roce,
                'operating_margin': op_margin,
                'net_margin': net_margin,
                'margin_trend': 'Improving' if (op_trend and op_trend > 0) else 'Stable' if op_trend == 0 else 'Declining'
            })
            
            scores['profitability_score'] = ProfitabilityAnalyzer.score_profitability(
                roe, roce, op_margin, net_margin, op_trend, net_trend
            )
            
            # 2. Growth Analysis
            growth_metrics = GrowthAnalyzer.calculate_growth_metrics(income_stmt, info)
            if growth_metrics:
                metrics.update(growth_metrics)
            
            scores['growth_score'] = GrowthAnalyzer.score_growth(growth_metrics)
            
            # 3. Valuation Analysis
            valuation_metrics = ValuationAnalyzer.calculate_valuation_metrics(info, growth_metrics)
            if valuation_metrics:
                metrics.update(valuation_metrics)
            
            scores['valuation_score'] = ValuationAnalyzer.score_valuation(valuation_metrics)
            
            # 4. Balance Sheet Analysis
            debt_metrics = BalanceSheetAnalyzer.calculate_debt_metrics(income_stmt, balance_sheet)
            if debt_metrics:
                metrics.update(debt_metrics)
            
            scores['balance_sheet_score'] = BalanceSheetAnalyzer.score_balance_sheet(debt_metrics)
            
            # 5. Cash Flow Analysis
            cf_metrics = CashFlowAnalyzer.calculate_cash_flow_metrics(income_stmt, cash_flow)
            if cf_metrics:
                metrics.update(cf_metrics)
            
            scores['cash_flow_score'] = CashFlowAnalyzer.score_cash_flow(cf_metrics)
            
            # 6. Governance Analysis
            gov_metrics = GovernanceAnalyzer.calculate_governance_metrics(info)
            if gov_metrics:
                metrics.update(gov_metrics)
            
            scores['governance_score'] = GovernanceAnalyzer.score_governance(gov_metrics)
            
            # 7. Composite Score & Classification
            scores['composite_score'] = StockClassifier.calculate_composite_score(scores)
            classification = StockClassifier.classify_stock(metrics, scores)
            risk_flags = StockClassifier.generate_risk_flags(metrics)
            
            # Combine all results
            result = {
                'symbol': symbol,
                'company_name': info.get('longName', symbol),
                'sector': info.get('sector', 'Unknown'),
                'industry': info.get('industry', 'Unknown'),
                **metrics,
                **scores,
                'classification': classification,
                'risk_flags': risk_flags,
                'market_cap': info.get('marketCap', None),
                'current_price': info.get('currentPrice', None)
            }
            
            return result
            
        except Exception as e:
            print(f"  ✗ Error analyzing {symbol}: {str(e)[:100]}")
            return None
    
    def run_screening(self, stock_universe_df, limit=None):
        """Run the screening process on the stock universe"""
        
        print("\n" + "="*80)
        print("INDIAN STOCK FUNDAMENTAL ANALYSIS & MULTIBAGGER SCREENER")
        print("="*80)
        print(f"\nStart Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Stock Universe: {len(stock_universe_df)} stocks")
        
        if limit:
            stock_universe_df = stock_universe_df.head(limit)
            print(f"Processing limited to first {limit} stocks for testing")
        
        total_stocks = len(stock_universe_df)
        successful = 0
        failed = 0
        
        print("\n" + "-"*80)
        print("PROCESSING STOCKS...")
        print("-"*80 + "\n")
        
        for idx, row in stock_universe_df.iterrows():
            symbol = row['SYMBOL']
            print(f"[{idx+1}/{total_stocks}] Processing {symbol}...", end='')
            
            # Fetch data
            stock_data = DataAcquisition.fetch_stock_data(symbol)
            
            if stock_data is None:
                print(" ✗ No data")
                failed += 1
                continue
            
            # Analyze stock
            result = self.analyze_stock(symbol, stock_data)
            
            if result:
                self.results.append(result)
                print(f" ✓ Score: {result['composite_score']:.1f} | {result['classification']}")
                successful += 1
            else:
                print(" ✗ Analysis failed")
                failed += 1
            
            # Rate limiting
            if (idx + 1) % Config.BATCH_SIZE == 0:
                time.sleep(Config.DELAY_BETWEEN_BATCHES)
        
        print("\n" + "-"*80)
        print(f"PROCESSING COMPLETE")
        print(f"Successful: {successful} | Failed: {failed}")
        print("-"*80 + "\n")
    
    def generate_outputs(self):
        """Generate ranked outputs and save to CSV files"""
        
        if not self.results:
            print("No results to generate outputs!")
            return
        
        # Create main dataframe
        df = pd.DataFrame(self.results)
        
        # Sort by composite score
        df = df.sort_values('composite_score', ascending=False)
        
        # Generate timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Output directory
        os.makedirs(self.config.OUTPUT_PATH, exist_ok=True)
        
        # List to store all generated file paths for Telegram
        files_to_send = []
        
        # 1. Save complete results
        full_output = os.path.join(self.config.OUTPUT_PATH, f'stock_analysis_complete_{timestamp}.csv')
        df.to_csv(full_output, index=False)
        print(f"✓ Saved complete analysis: {full_output}")
        files_to_send.append(full_output)
        
        # 2. Save High Quality Compounders
        hqc_df = df[df['classification'] == 'High Quality Compounder']
        hqc_output = None
        if len(hqc_df) > 0:
            hqc_output = os.path.join(self.config.OUTPUT_PATH, f'high_quality_compounders_{timestamp}.csv')
            hqc_df.to_csv(hqc_output, index=False)
            print(f"✓ Saved {len(hqc_df)} High Quality Compounders: {hqc_output}")
            files_to_send.append(hqc_output)
        
        # 3. Save Emerging Multibaggers
        multibagger_df = df[df['classification'] == 'Emerging Multibagger']
        mb_output = None
        if len(multibagger_df) > 0:
            mb_output = os.path.join(self.config.OUTPUT_PATH, f'emerging_multibaggers_{timestamp}.csv')
            multibagger_df.to_csv(mb_output, index=False)
            print(f"✓ Saved {len(multibagger_df)} Emerging Multibaggers: {mb_output}")
            files_to_send.append(mb_output)
        
        # 4. Generate summary report
        report_path = self._generate_summary_report(df, timestamp)
        if report_path:
            files_to_send.append(report_path)
        
        # 5. Send files to Telegram if enabled
        if self.config.TELEGRAM_ENABLED and self.config.TELEGRAM_BOT_TOKEN:
            self._send_files_to_telegram(files_to_send, df, timestamp)
        
        return df
    
    def _send_files_to_telegram(self, file_paths: List[str], df, timestamp: str):
        """Send all generated files to Telegram bot"""
        print("\n" + "-"*80)
        print("SENDING FILES TO TELEGRAM...")
        print("-"*80 + "\n")
        
        try:
            # Initialize Telegram bot
            bot = TelegramBot(
                bot_token=self.config.TELEGRAM_BOT_TOKEN,
                chat_id=self.config.TELEGRAM_CHAT_ID
            )
            
            # Create summary message
            hqc_count = len(df[df['classification'] == 'High Quality Compounder'])
            mb_count = len(df[df['classification'] == 'Emerging Multibagger'])
            
            summary_message = f"""
<b>📊 Stock Screening Results</b>

<i>Analysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</i>

📈 <b>Summary:</b>
• Total Stocks Analyzed: {len(df)}
• High Quality Compounders: {hqc_count}
• Emerging Multibaggers: {mb_count}
• Average Composite Score: {df['composite_score'].mean():.2f}

📎 <b>Sending {len(file_paths)} file(s)...</b>
            """.strip()
            
            # Send files
            results = bot.send_multiple_files(file_paths, summary_message)
            
            # Print results
            print(f"✓ Telegram delivery: {results['successful']}/{results['total']} files sent successfully")
            if results['failed'] > 0:
                print(f"  ⚠ {results['failed']} file(s) failed to send")
            
        except Exception as e:
            print(f"  ✗ Error sending to Telegram: {e}")
            print("  (Files are still saved locally)")
    
    def _generate_summary_report(self, df, timestamp):
        """Generate a summary report"""
        
        report_path = os.path.join(self.config.OUTPUT_PATH, f'screening_summary_{timestamp}.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("STOCK SCREENING SUMMARY REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Stocks Analyzed: {len(df)}\n\n")
            
            # Classification breakdown
            f.write("-"*80 + "\n")
            f.write("CLASSIFICATION BREAKDOWN:\n")
            f.write("-"*80 + "\n")
            classification_counts = df['classification'].value_counts()
            for classification, count in classification_counts.items():
                f.write(f"{classification}: {count} ({count/len(df)*100:.1f}%)\n")
            
            # Top 10 by composite score
            f.write("\n" + "-"*80 + "\n")
            f.write("TOP 10 STOCKS BY COMPOSITE SCORE:\n")
            f.write("-"*80 + "\n")
            top10 = df.nlargest(10, 'composite_score')[['symbol', 'company_name', 'composite_score', 'classification', 'sector']]
            f.write(top10.to_string(index=False))
            
            # High Quality Compounders
            hqc_df = df[df['classification'] == 'High Quality Compounder']
            if len(hqc_df) > 0:
                f.write("\n\n" + "-"*80 + "\n")
                f.write(f"HIGH QUALITY COMPOUNDERS ({len(hqc_df)}):\n")
                f.write("-"*80 + "\n")
                hqc_display = hqc_df[['symbol', 'company_name', 'roce', 'eps_cagr_5y', 'peg_ratio', 'composite_score']].head(10)
                f.write(hqc_display.to_string(index=False))
            
            # Emerging Multibaggers
            mb_df = df[df['classification'] == 'Emerging Multibagger']
            if len(mb_df) > 0:
                f.write("\n\n" + "-"*80 + "\n")
                f.write(f"EMERGING MULTIBAGGERS ({len(mb_df)}):\n")
                f.write("-"*80 + "\n")
                mb_display = mb_df[['symbol', 'company_name', 'roce', 'eps_cagr_5y', 'peg_ratio', 'composite_score']].head(10)
                f.write(mb_display.to_string(index=False))
            
            # Score distribution
            f.write("\n\n" + "-"*80 + "\n")
            f.write("SCORE DISTRIBUTION:\n")
            f.write("-"*80 + "\n")
            f.write(f"Mean Composite Score: {df['composite_score'].mean():.2f}\n")
            f.write(f"Median Composite Score: {df['composite_score'].median():.2f}\n")
            f.write(f"Std Dev: {df['composite_score'].std():.2f}\n")
            f.write(f"Min: {df['composite_score'].min():.2f}\n")
            f.write(f"Max: {df['composite_score'].max():.2f}\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        print(f"✓ Saved summary report: {report_path}")
        return report_path


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    
    print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                                                                            ║
║   INDIAN STOCK FUNDAMENTAL ANALYSIS & MULTIBAGGER SCREENER                 ║
║   --------------------------------------------------------                 ║
║   A comprehensive Python system for identifying fundamentally strong,      ║
║   high-growth, undervalued businesses for 3-5 year long-term investing     ║
║                                                                            ║
╚════════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Initialize screener
    screener = StockScreener()
    
    # Load stock universe
    print("Loading stock universe...")
    stock_universe = DataAcquisition.load_stock_universe(Config.INPUT_FILE)
    
    if stock_universe is None:
        print("Failed to load stock universe. Exiting.")
        return
    
    # Run screening (use limit parameter for testing, e.g., limit=20)
    # Remove or increase limit for full analysis
    screener.run_screening(stock_universe, limit=5000)  # Testing with 50 stocks
    
    # Generate outputs
    print("\n" + "="*80)
    print("GENERATING OUTPUTS...")
    print("="*80 + "\n")
    
    results_df = screener.generate_outputs()
    
    print("\n" + "="*80)
    print("SCREENING COMPLETE!")
    print("="*80)
    print(f"\nTotal stocks analyzed: {len(screener.results)}")
    print(f"Output location: {Config.OUTPUT_PATH}")
    print(f"\nFiles generated:")
    print("  1. stock_analysis_complete_[timestamp].csv - All analyzed stocks")
    print("  2. high_quality_compounders_[timestamp].csv - HQC stocks")
    print("  3. emerging_multibaggers_[timestamp].csv - Emerging multibaggers")
    print("  4. screening_summary_[timestamp].txt - Summary report")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
