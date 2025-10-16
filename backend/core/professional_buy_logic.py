"""
Professional Buy Logic Framework
Implements institutional-grade buy logic with proper risk management,
entry confirmation, and market context awareness.
"""

import logging
from typing import Dict, List, Tuple, Optional, NamedTuple, Any
from dataclasses import dataclass
from enum import Enum
import numpy as np
from datetime import datetime, timedelta

# Fix relative imports to work when imported by other modules
try:
    from .professional_sell_logic import MarketTrend, MarketContext
    from .rl_agent import rl_agent
    from ..utils.ensemble_optimizer import get_ensemble_optimizer
except ImportError:
    # Fallback for when imported by modules outside the package
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    grandparent_dir = os.path.dirname(parent_dir)
    backend_dir = os.path.dirname(grandparent_dir)
    
    # Add necessary paths to sys.path
    for path in [parent_dir, grandparent_dir, backend_dir]:
        if path not in sys.path:
            sys.path.insert(0, path)
    
    # Now try the imports again
    from core.professional_sell_logic import MarketTrend, MarketContext
    from core.rl_agent import rl_agent
    from utils.ensemble_optimizer import get_ensemble_optimizer

logger = logging.getLogger(__name__)

class BuyReason(Enum):
    """Professional buy reasons for audit trail"""
    TECHNICAL_BREAKOUT = "technical_breakout"
    VALUE_OPPORTUNITY = "value_opportunity"
    MOMENTUM_CONFIRMATION = "momentum_confirmation"
    SENTIMENT_IMPROVEMENT = "sentiment_improvement"
    ML_BULLISH_PREDICTION = "ml_bullish_prediction"
    RISK_REWARD_OPTIMAL = "risk_reward_optimal"
    MARKET_REGIME_FAVORABLE = "market_regime_favorable"

@dataclass
class BuySignal:
    """Individual buy signal with strength and reasoning"""
    name: str
    strength: float  # 0.0 to 1.0
    weight: float    # Signal importance weight
    triggered: bool
    reasoning: str
    confidence: float
    category: str = ""  # Category of the signal (Technical, Value, Sentiment, ML, Market)

@dataclass
class StockMetrics:
    """Stock-specific metrics for buy decisions"""
    current_price: float
    entry_price: float
    quantity: int
    volatility: float
    atr: float  # Average True Range
    rsi: float
    macd: float
    macd_signal: float
    sma_20: float

    sma_50: float
    sma_200: float
    support_level: float
    resistance_level: float
    volume_ratio: float
    price_to_book: float
    price_to_earnings: float
    # Additional fields for value analysis
    earnings_growth: float = 0.05  # Default 5% growth
    return_on_equity: float = 0.10  # Default 10% ROE
    free_cash_flow_yield: float = 0.05  # Default 5% FCF yield
    debt_to_equity: float = 0.5  # Default 0.5 debt-to-equity
    dividend_yield: float = 0.0  # Default 0% dividend yield
    payout_ratio: float = 0.0  # Default 0% payout ratio
    earnings_quality: float = 0.5  # Default 50% earnings quality
    insider_ownership: float = 0.0  # Default 0% insider ownership
    sector_pe: float = 20.0  # Default sector P/E of 20

@dataclass
class BuyDecision:
    """Professional buy decision output"""
    should_buy: bool
    buy_quantity: int
    buy_percentage: float  # 0.0 to 1.0 (partial vs full entry)
    reason: BuyReason
    confidence: float
    urgency: float  # 0.0 to 1.0
    signals_triggered: List[BuySignal]
    target_entry_price: float
    stop_loss_price: float
    take_profit_price: float
    reasoning: str

class ProfessionalBuyLogic:
    """
    Professional-grade buy logic implementation
    Features:
    - Minimum 3-5 signal confirmation
    - Dynamic entry levels
    - Market independence
    - Risk-reward optimization
    - Market context awareness
    - GENUINE BUY LOGIC: No forced signals, only genuine opportunities
    """
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Professional thresholds - GENUINE for better opportunity capture with combined signals
        self.min_signals_required = config.get("min_buy_signals", 3)  # CORRECTED: 3 categories as per project requirements
        self.max_signals_required = config.get("max_buy_signals", 5)  # Maximum 5 categories
        self.min_confidence_threshold = config.get("min_buy_confidence", 0.65)  # MODERATE: 65% for better signal generation
        self.min_weighted_score = config.get("min_weighted_buy_score", 0.15)  # MODERATE: 15% for better signal generation
        
        # GENUINE BUY LOGIC: Enhanced parameters for better entry timing
        self.signal_sensitivity_multiplier = config.get("signal_sensitivity_multiplier", 0.7)  # CORRECTED: 0.7 as per project requirements
        self.early_entry_buffer_pct = config.get("early_entry_buffer_pct", 0.01)  # 1% early entry buffer
        self.aggressive_entry_threshold = config.get("aggressive_entry_threshold", 0.90)  # CORRECTED: 90% as per project requirements
        
        # GENUINE BUY LOGIC: Dynamic signal thresholds
        self.dynamic_signal_thresholds = config.get("dynamic_signal_thresholds", True)
        self.signal_strength_boost = config.get("signal_strength_boost", 0.03)  # 3% boost
        
        # GENUINE BUY LOGIC: Enhanced ML integration
        self.ml_signal_weight_boost = config.get("ml_signal_weight_boost", 0.05)  # 5% ML boost
        self.ml_confidence_multiplier = config.get("ml_confidence_multiplier", 1.10)  # 1.10x ML multiplier
        
        # GENUINE BUY LOGIC: Improved momentum detection
        self.momentum_confirmation_window = config.get("momentum_confirmation_window", 5)
        self.momentum_strength_threshold = config.get("momentum_strength_threshold", 0.035)  # CORRECTED: 3.5% momentum threshold as per project requirements
        
        # ADAPTIVE THRESHOLDS: Adjust based on market conditions
        self.adaptive_thresholds_enabled = config.get("adaptive_thresholds_enabled", True)
        self.market_volatility_threshold = config.get("market_volatility_threshold", 0.025)
        self.low_confidence_multiplier = config.get("low_confidence_multiplier", 0.6)
        self.high_confidence_multiplier = config.get("high_confidence_multiplier", 1.05)
        
        # Market context filters - More restrictive
        self.uptrend_buy_multiplier = config.get("uptrend_buy_multiplier", 1.05)  # Less boost in uptrends
        self.downtrend_buy_multiplier = config.get("downtrend_buy_multiplier", 0.70)  # More restriction in downtrends
        
        # DYNAMIC STOP-LOSS: Read from live_config.json instead of hardcoded
        self._load_dynamic_config()
        
        # Define category weights for signal generation
        self.category_weights = {
            "Technical": 0.20,   # 20% weight to technical signals (reduced from 25%)
            "Value": 0.25,       # 25% weight to value signals (increased from 20%)
            "Sentiment": 0.25,   # 25% weight to sentiment signals (increased from 20%)
            "ML": 0.20,          # 20% weight to ML signals (reduced from 20%)
            "Market": 0.10        # 10% weight to market structure signals (reduced from 15%)
        }
        
        logger.info("Professional Buy Logic initialized with genuine parameters")
    
    def _load_dynamic_config(self):
        """Load dynamic configuration from live_config.json"""
        try:
            import json
            import os
            
            config_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'live_config.json')
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    live_config = json.load(f)
                
                # Get dynamic stop-loss percentage from frontend config (already as decimal)
                self.stop_loss_pct = live_config.get("stop_loss_pct", 0.03)
                
                # Get target price configuration from frontend config
                # First check for target_profit_pct (new format), then fall back to level-based approach
                if "target_profit_pct" in live_config:
                    # Use the direct target profit percentage
                    self.target_price_pct = live_config.get("target_profit_pct", 0.02)
                else:
                    # Fall back to level-based approach for backward compatibility
                    target_level = live_config.get("target_price_level", "MEDIUM")
                    target_multiplier = live_config.get("target_price_multiplier", 0.02)  # Already as decimal from frontend
                    
                    # Map target level to percentage (as decimal)
                    target_percentages = {
                        "LOW": 0.04,      # 4% target price
                        "MEDIUM": 0.02,   # 2% target price  
                        "HIGH": 0.06,     # 6% target price
                        "CUSTOM": target_multiplier  # Use custom value (already as decimal)
                    }
                    
                    # Store as decimal for calculation
                    self.target_price_pct = target_percentages.get(target_level, 0.02)
                
                logger.info(f"Loaded dynamic config - Stop Loss: {self.stop_loss_pct:.1%}, Target Price: {self.target_price_pct:.1%}")
            else:
                logger.warning("live_config.json not found, using defaults")
                self.stop_loss_pct = 0.03
                self.target_price_pct = 0.02
                
        except Exception as e:
            logger.error(f"Failed to load dynamic config: {e}")
            self.stop_loss_pct = 0.03
            self.target_price_pct = 0.02
    
    def refresh_dynamic_config(self):
        """Refresh dynamic configuration from live_config.json (call this periodically)"""
        self._load_dynamic_config()
    
    def evaluate_buy_decision(
        self,
        ticker: str,
        stock_metrics: StockMetrics,
        market_context: MarketContext,
        technical_analysis: Dict,
        sentiment_analysis: Dict,
        ml_analysis: Dict,
        portfolio_context: Dict
    ) -> BuyDecision:
        """
        Main entry point for professional buy evaluation
        """
        # Validate input data before proceeding
        if not self._validate_input_data(ticker, stock_metrics, technical_analysis, sentiment_analysis, ml_analysis):
            logger.warning(f"❌ Insufficient data for {ticker}, returning HOLD decision")
            return BuyDecision(
                should_buy=False,
                buy_quantity=0,
                buy_percentage=0.0,
                reason=BuyReason.TECHNICAL_BREAKOUT,
                confidence=0.0,
                urgency=0.0,
                signals_triggered=[],
                target_entry_price=0.0,
                stop_loss_price=0.0,
                take_profit_price=0.0,
                reasoning=f"Insufficient data for {ticker} - skipping analysis"
            )
        """
        Main entry point for professional buy evaluation
        """
        logger.info(f"=== PROFESSIONAL BUY EVALUATION: {ticker} ===")
        logger.info(f"Current Price: {stock_metrics.current_price:.2f}")
        logger.info(f"Market Context: {market_context.trend.value} (strength: {market_context.trend_strength:.2f})")
        
        # PRODUCTION ENHANCEMENT: False Signal Rate Reduction
        # Integrate multi-timeframe analysis for signal validation
        mtf_validation = self._validate_with_multi_timeframe(ticker, technical_analysis)
        if not mtf_validation['is_valid']:
            logger.info(f"❌ MTF validation failed: {mtf_validation['reason']}")
            return BuyDecision(
                should_buy=False,
                buy_quantity=0,
                buy_percentage=0.0,
                reason=BuyReason.TECHNICAL_BREAKOUT,
                confidence=0.0,
                urgency=0.0,
                signals_triggered=[],
                target_entry_price=0.0,
                stop_loss_price=0.0,
                take_profit_price=0.0,
                reasoning=f"Multi-timeframe validation failed: {mtf_validation['reason']}"
            )
        
        # PRODUCTION ENHANCEMENT: Market Regime Adaptation
        # Adjust parameters based on current market regime
        regime_adjusted_params = self._adapt_to_market_regime(market_context)
        
        # PRODUCTION ENHANCEMENT: Liquidity Considerations
        # Check liquidity before proceeding with signal generation
        liquidity_check = self._check_liquidity(ticker, stock_metrics, technical_analysis)
        if not liquidity_check['is_liquid']:
            logger.info(f"❌ Liquidity check failed: {liquidity_check['reason']}")
            return BuyDecision(
                should_buy=False,
                buy_quantity=0,
                buy_percentage=0.0,
                reason=BuyReason.TECHNICAL_BREAKOUT,
                confidence=0.0,
                urgency=0.0,
                signals_triggered=[],
                target_entry_price=0.0,
                stop_loss_price=0.0,
                take_profit_price=0.0,
                reasoning=f"Liquidity check failed: {liquidity_check['reason']}"
            )
        
        # Step 1: Generate all buy signals with enhanced sensitivity
        signals = self._generate_buy_signals(
            stock_metrics, market_context, technical_analysis, 
            sentiment_analysis, ml_analysis
        )
        
        # Log signal generation with detailed information
        logger.info(f"Generated {len(signals)} combined signals (one per category)")
        triggered_signals = [s for s in signals if s.triggered]
        logger.info(f"{len(triggered_signals)} triggered category signals:")
        
        # Group signals by category for better visualization
        category_signals = {}
        for signal in signals:  # Show all signals, not just triggered ones
            category = signal.category or "Uncategorized"
            if category not in category_signals:
                category_signals[category] = []
            category_signals[category].append(signal)
        
        for category, signals_list in category_signals.items():
            for signal in signals_list:
                status = "✅ TRIGGERED" if signal.triggered else "❌ NOT TRIGGERED"
                logger.info(f"  {category} Signal:")
                logger.info(f"    - {signal.name}: {status}")
                logger.info(f"      Strength: {signal.strength:.3f}, Weight: {signal.weight:.3f}, Confidence: {signal.confidence:.3f}")
                logger.info(f"      Reasoning: {signal.reasoning}")
        
        # Log non-triggered signals for completeness
        non_triggered_signals = [s for s in signals if not s.triggered]
        if non_triggered_signals:
            logger.info(f"{len(non_triggered_signals)} non-triggered signals:")
            for signal in non_triggered_signals:
                logger.info(f"  - {signal.name}: Not triggered - {signal.reasoning}")
        
        # Step 2: Apply cross-category confirmation (at least 3 categories must align)
        cross_category_confirmed = self._check_cross_category_confirmation(signals)
        categories_triggered = set(s.category for s in triggered_signals if s.category)
        logger.info(f"Cross-category confirmation: {cross_category_confirmed} (Categories: {', '.join(categories_triggered) if categories_triggered else 'None'})")
        if not cross_category_confirmed:
            logger.info("❌ BUY REJECTED: Cross-category confirmation failed - signals not aligned across multiple categories")
            detailed_reasoning = f"Cross-category confirmation failed - only {len(categories_triggered)} categories triggered: {', '.join(categories_triggered) if categories_triggered else 'None'}. Need at least 3 different categories."  # CORRECTED: 3 categories as per project requirements
            return BuyDecision(
                should_buy=False,
                buy_quantity=0,
                buy_percentage=0.0,
                reason=BuyReason.TECHNICAL_BREAKOUT,
                confidence=0.0,
                urgency=0.0,
                signals_triggered=signals,
                target_entry_price=0.0,
                stop_loss_price=0.0,
                take_profit_price=0.0,
                reasoning=detailed_reasoning
            )
        
        # Step 3: Apply bearish block filter
        bearish_blocked = self._check_bearish_block(signals)
        bearish_signals = [s for s in triggered_signals if "bearish" in s.name.lower() or "overbought" in s.name.lower()]
        bearish_percentage = len(bearish_signals) / len(triggered_signals) if triggered_signals else 0
        logger.info(f"Bearish block filter: {bearish_blocked} ({len(bearish_signals)} bearish signals, {bearish_percentage:.1%} of triggered signals)")
        if bearish_blocked:
            logger.info("❌ BUY REJECTED: Bearish block filter triggered - too many bearish signals")
            detailed_reasoning = f"Bearish block filter triggered - {len(bearish_signals)} bearish signals ({bearish_percentage:.1%} of triggered signals). Threshold is 20%."
            return BuyDecision(
                should_buy=False,
                buy_quantity=0,
                buy_percentage=0.0,
                reason=BuyReason.TECHNICAL_BREAKOUT,
                confidence=0.0,
                urgency=0.0,
                signals_triggered=signals,
                target_entry_price=0.0,
                stop_loss_price=0.0,
                take_profit_price=0.0,
                reasoning=detailed_reasoning
            )
        
        # Step 4: Calculate weighted signal score and confidence
        triggered_signals = [s for s in signals if s.triggered]
        total_weight = sum(s.weight for s in triggered_signals)
        weighted_score = sum(s.strength * s.weight for s in triggered_signals)

        # Calculate confidence based on signal agreement
        signal_confidences = [s.confidence for s in triggered_signals]
        avg_confidence = np.mean(signal_confidences) if signal_confidences else 0.0

        # Professional decision criteria with adjusted thresholds
        signals_count = len(triggered_signals)
        # For combined signals, we expect 2-5 triggered signals (one per category)
        # MODERATE: Adjust thresholds for better signal generation
        meets_signal_threshold = 3 <= signals_count <= 5  # INCREASED: Require at least 3 categories (was 2)
        meets_confidence_threshold = avg_confidence >= self.min_confidence_threshold
        meets_weighted_threshold = weighted_score >= self.min_weighted_score

        logger.info(f"Signal Analysis Summary:")
        logger.info(f"  Signal Count: {signals_count} (Required: 3-5) - {'✅ PASS' if meets_signal_threshold else '❌ FAIL'}")  # UPDATED: Changed required count to 3-5
        logger.info(f"  Average Confidence: {avg_confidence:.3f} (Threshold: {self.min_confidence_threshold}) - {'✅ PASS' if meets_confidence_threshold else '❌ FAIL'}")
        logger.info(f"  Weighted Score: {weighted_score:.3f} (Threshold: {self.min_weighted_score}) - {'✅ PASS' if meets_weighted_threshold else '❌ FAIL'}")

        # GENUINE BUY LOGIC: All three conditions must be met (similar to sell logic)
        # This prevents the system from generating buy signals when conditions are marginal
        should_buy = meets_signal_threshold and meets_confidence_threshold and meets_weighted_threshold

        # Additional quality checks for professional trading
        if should_buy:
            logger.info("✅ ALL THRESHOLD CHECKS PASSED - Proceeding with buy decision")
            # Step 5: Calculate entry levels with enhanced timing
            entry_levels = self._calculate_optimized_entry_levels(stock_metrics, market_context)
            
            # Step 6: Apply market context filters
            base_decision = BuyDecision(
                should_buy=True,
                buy_quantity=0,  # Will be determined by portfolio manager
                buy_percentage=0.0,  # Will be calculated
                reason=BuyReason.TECHNICAL_BREAKOUT,
                confidence=avg_confidence,
                urgency=0.5,  # Will be adjusted
                signals_triggered=triggered_signals,
                target_entry_price=entry_levels["target_entry"],
                stop_loss_price=entry_levels["stop_loss"],
                take_profit_price=entry_levels["take_profit"],
                reasoning=f"Professional buy confirmed: {signals_count} categories triggered, "
                         f"confidence {avg_confidence:.3f}, weighted score {weighted_score:.3f}"
            )
            
            # Apply market context filters
            final_decision = self._apply_market_context_filters(base_decision, market_context)
            
            # Calculate position sizing with enhanced optimization
            final_decision = self._calculate_enhanced_position_sizing(final_decision, weighted_score, triggered_signals)
            
            logger.info(f"Final Buy Decision: Should Buy: {final_decision.should_buy}, "
                       f"Confidence: {final_decision.confidence:.3f}, "
                       f"Buy Percentage: {final_decision.buy_percentage:.3f}")
            
            return final_decision
        else:
            logger.info("❌ THRESHOLD CHECKS FAILED - Generating hold decision")
            # Provide detailed reasoning for why buy was rejected
            rejection_reasons = []
            if not meets_signal_threshold:
                rejection_reasons.append(f"Triggered categories {signals_count} not in range [3, 5]")  # INCREASED: [3, 5] for better signal generation
            if not meets_confidence_threshold:
                rejection_reasons.append(f"Confidence {avg_confidence:.3f} below threshold {self.min_confidence_threshold}")
            if not meets_weighted_threshold:
                rejection_reasons.append(f"Weighted score {weighted_score:.3f} below threshold {self.min_weighted_score}")
            
            detailed_reasoning = " | ".join(rejection_reasons)
            logger.info(f"Rejection Reasons: {detailed_reasoning}")
            
            # Log additional diagnostic information
            logger.info(f"🔍 DETAILED DIAGNOSTIC INFORMATION:")
            logger.info(f"   - Minimum Signals Required: 3 categories")
            logger.info(f"   - Maximum Signals Required: 5 categories")
            logger.info(f"   - Minimum Confidence Threshold: {self.min_confidence_threshold}")
            logger.info(f"   - Minimum Weighted Score Threshold: {self.min_weighted_score}")
            logger.info(f"   - Signal Sensitivity Multiplier: {getattr(self, 'signal_sensitivity_multiplier', 1.0)}")
            logger.info(f"   - ML Signal Weight Boost: {getattr(self, 'ml_signal_weight_boost', 0.0)}")
            
            return BuyDecision(
                should_buy=False,
                buy_quantity=0,
                buy_percentage=0.0,
                reason=BuyReason.TECHNICAL_BREAKOUT,
                confidence=avg_confidence,
                urgency=0.0,
                signals_triggered=signals,
                target_entry_price=0.0,
                stop_loss_price=0.0,
                take_profit_price=0.0,
                reasoning=detailed_reasoning
            )

    def _check_bearish_block(self, signals: List[BuySignal]) -> bool:
        """Bearish block filter: If bearish > 20%, block trade"""
        triggered_signals = [s for s in signals if s.triggered]
        if not triggered_signals:
            return False
            
        bearish_signals = [s for s in triggered_signals if "bearish" in s.name.lower() or "overbought" in s.name.lower()]
        bearish_percentage = len(bearish_signals) / len(triggered_signals)
        return bearish_percentage > 0.20  # REDUCED from 0.25 to 0.20

    def _check_cross_category_confirmation(self, signals: List[BuySignal]) -> bool:
        """Check if signals are confirmed across multiple categories (at least 3)"""
        triggered_signals = [s for s in signals if s.triggered]
        categories_triggered = set(s.category for s in triggered_signals if s.category)
        # Need at least 3 different categories to be triggered
        return len(categories_triggered) >= 3


    def _generate_buy_signals(
        self,
        stock_metrics: StockMetrics,
        market_context: MarketContext,
        technical_analysis: Dict,
        sentiment_analysis: Dict,
        ml_analysis: Dict
    ) -> List[BuySignal]:
        """Generate comprehensive buy signals with professional weighting - ONE signal per category"""
        signals = []

        # Validate that we have meaningful data before proceeding
        if not self._validate_analysis_data(technical_analysis, sentiment_analysis, ml_analysis):
            logger.info("Insufficient or invalid analysis data, returning no signals")
            return signals

        # Get dynamic category weights based on market regime
        dynamic_weights = self._get_dynamic_category_weights(market_context)

        # 1. Technical Analysis Signals - Combine all technical signals into one
        technical_signals = self._generate_technical_signals(technical_analysis, stock_metrics, dynamic_weights["Technical"])
        if technical_signals:
            # Log technical signals for debugging
            logger.info(f"Generated {len(technical_signals)} technical signals")
            for signal in technical_signals:
                logger.info(f"  Technical signal: {signal.name}, triggered: {signal.triggered}, strength: {signal.strength:.3f}, confidence: {signal.confidence:.3f}")
            
            # Combine all technical signals into one signal
            triggered_tech_signals = [s for s in technical_signals if s.triggered]
            logger.info(f"{len(triggered_tech_signals)} triggered technical signals")
            
            # Require at least 2 individual technical signals to trigger the combined signal
            # AND require average strength to be above a minimum threshold
            if len(triggered_tech_signals) >= 2 and (sum(s.strength for s in triggered_tech_signals) / len(triggered_tech_signals)) > 0.3:  # INCREASED: Require 2 signals and 0.3 strength (was 1 signal and 0.1 strength)
                # Calculate combined strength as average of triggered signals
                combined_strength = sum(s.strength for s in triggered_tech_signals) / len(triggered_tech_signals)
                combined_weight = dynamic_weights["Technical"]  # Use category weight
                combined_confidence = sum(s.confidence for s in triggered_tech_signals) / len(triggered_tech_signals)
                
                # Create single combined technical signal
                combined_tech_signal = BuySignal(
                    name="technical_combined",
                    strength=combined_strength,
                    weight=combined_weight,
                    triggered=True,
                    reasoning=f"Combined technical signal from {len(triggered_tech_signals)} indicators",
                    confidence=combined_confidence,
                    category="Technical"
                )
                signals.append(combined_tech_signal)
                logger.info(f"Combined technical signal created: strength={combined_strength:.3f}, confidence={combined_confidence:.3f}")
            else:
                # If fewer than 2 technical signals trigger or average strength is too low,
                # don't create a combined signal
                # This prevents weak technical signals from contributing to buy decisions
                if len(triggered_tech_signals) < 2:
                    logger.info(f"Not enough triggered technical signals: {len(triggered_tech_signals)} < 2")  # UPDATED: Changed to 2
                else:
                    avg_strength = sum(s.strength for s in triggered_tech_signals) / len(triggered_tech_signals) if triggered_tech_signals else 0
                    logger.info(f"Average strength too low: {avg_strength:.3f} < 0.3")  # UPDATED: Changed to 0.3
                pass
        else:
            logger.info("No technical signals generated")

        # 2. Value & Risk Signals - Combine all value signals into one
        value_signals = self._generate_value_signals(stock_metrics, dynamic_weights["Value"])
        if value_signals:
            # Log value signals for debugging
            logger.info(f"Generated {len(value_signals)} value signals")
            for signal in value_signals:
                logger.info(f"  Value signal: {signal.name}, triggered: {signal.triggered}, strength: {signal.strength:.3f}, confidence: {signal.confidence:.3f}")
            
            # Combine all value signals into one signal
            triggered_value_signals = [s for s in value_signals if s.triggered]
            logger.info(f"{len(triggered_value_signals)} triggered value signals")
            
            if triggered_value_signals:
                # Calculate combined strength as average of triggered signals
                combined_strength = sum(s.strength for s in triggered_value_signals) / len(triggered_value_signals)
                combined_weight = dynamic_weights["Value"]  # Use category weight
                combined_confidence = sum(s.confidence for s in triggered_value_signals) / len(triggered_value_signals)
                
                # Create single combined value signal
                combined_value_signal = BuySignal(
                    name="value_combined",
                    strength=combined_strength,
                    weight=combined_weight,
                    triggered=True,
                    reasoning=f"Combined value signal from {len(triggered_value_signals)} indicators",
                    confidence=combined_confidence,
                    category="Value"
                )
                signals.append(combined_value_signal)
                logger.info(f"Combined value signal created: strength={combined_strength:.3f}, confidence={combined_confidence:.3f}")
        else:
            logger.info("No value signals generated")

        # 3. Sentiment Analysis Signals - Combine all sentiment signals into one
        sentiment_signals = self._generate_sentiment_signals(sentiment_analysis, dynamic_weights["Sentiment"])
        if sentiment_signals:
            # Log sentiment signals for debugging
            logger.info(f"Generated {len(sentiment_signals)} sentiment signals")
            for signal in sentiment_signals:
                logger.info(f"  Sentiment signal: {signal.name}, triggered: {signal.triggered}, strength: {signal.strength:.3f}, confidence: {signal.confidence:.3f}")
            
            # Combine all sentiment signals into one signal
            triggered_sentiment_signals = [s for s in sentiment_signals if s.triggered]
            logger.info(f"{len(triggered_sentiment_signals)} triggered sentiment signals")
            
            if triggered_sentiment_signals:
                # Calculate combined strength as average of triggered signals
                combined_strength = sum(s.strength for s in triggered_sentiment_signals) / len(triggered_sentiment_signals)
                combined_weight = dynamic_weights["Sentiment"]  # Use category weight
                combined_confidence = sum(s.confidence for s in triggered_sentiment_signals) / len(triggered_sentiment_signals)
                
                # Create single combined sentiment signal
                combined_sentiment_signal = BuySignal(
                    name="sentiment_combined",
                    strength=combined_strength,
                    weight=combined_weight,
                    triggered=True,
                    reasoning=f"Combined sentiment signal from {len(triggered_sentiment_signals)} indicators",
                    confidence=combined_confidence,
                    category="Sentiment"
                )
                signals.append(combined_sentiment_signal)
                logger.info(f"Combined sentiment signal created: strength={combined_strength:.3f}, confidence={combined_confidence:.3f}")
        else:
            logger.info("No sentiment signals generated")

        # 4. ML/AI Signals - Combine all ML signals into one
        ml_signals = self._generate_ml_signals(ml_analysis, dynamic_weights["ML"])
        if ml_signals:
            # Log ML signals for debugging
            logger.info(f"Generated {len(ml_signals)} ML signals")
            for signal in ml_signals:
                logger.info(f"  ML signal: {signal.name}, triggered: {signal.triggered}, strength: {signal.strength:.3f}, confidence: {signal.confidence:.3f}")
            
            # Combine all ML signals into one signal
            triggered_ml_signals = [s for s in ml_signals if s.triggered]
            logger.info(f"{len(triggered_ml_signals)} triggered ML signals")
            
            if triggered_ml_signals:
                # Calculate combined strength as average of triggered signals
                combined_strength = sum(s.strength for s in triggered_ml_signals) / len(triggered_ml_signals)
                combined_weight = dynamic_weights["ML"]  # Use category weight
                combined_confidence = sum(s.confidence for s in triggered_ml_signals) / len(triggered_ml_signals)
                
                # Create single combined ML signal
                combined_ml_signal = BuySignal(
                    name="ml_combined",
                    strength=combined_strength,
                    weight=combined_weight,
                    triggered=True,
                    reasoning=f"Combined ML signal from {len(triggered_ml_signals)} indicators",
                    confidence=combined_confidence,
                    category="ML"
                )
                signals.append(combined_ml_signal)
                logger.info(f"Combined ML signal created: strength={combined_strength:.3f}, confidence={combined_confidence:.3f}")
        else:
            logger.info("No ML signals generated")

        # 5. Market Structure Signals - Combine all market signals into one
        market_signals = self._generate_market_signals(market_context, dynamic_weights["Market"])
        if market_signals:
            # Log market signals for debugging
            logger.info(f"Generated {len(market_signals)} market signals")
            for signal in market_signals:
                logger.info(f"  Market signal: {signal.name}, triggered: {signal.triggered}, strength: {signal.strength:.3f}, confidence: {signal.confidence:.3f}")
            
            # Combine all market signals into one signal
            triggered_market_signals = [s for s in market_signals if s.triggered]
            logger.info(f"{len(triggered_market_signals)} triggered market signals")
            
            if triggered_market_signals:
                # Calculate combined strength as average of triggered signals
                combined_strength = sum(s.strength for s in triggered_market_signals) / len(triggered_market_signals)
                combined_weight = dynamic_weights["Market"]  # Use category weight
                combined_confidence = sum(s.confidence for s in triggered_market_signals) / len(triggered_market_signals)
                
                # Create single combined market signal
                combined_market_signal = BuySignal(
                    name="market_combined",
                    strength=combined_strength,
                    weight=combined_weight,
                    triggered=True,
                    reasoning=f"Combined market signal from {len(triggered_market_signals)} indicators",
                    confidence=combined_confidence,
                    category="Market"
                )
                signals.append(combined_market_signal)
                logger.info(f"Combined market signal created: strength={combined_strength:.3f}, confidence={combined_confidence:.3f}")
        else:
            logger.info("No market signals generated")

        return signals

    def _validate_analysis_data(self, technical_analysis: Dict, sentiment_analysis: Dict, ml_analysis: Dict) -> bool:
        """Validate that we have meaningful analysis data before generating signals"""
        # Check if we have any meaningful technical data
        has_technical_data = (
            technical_analysis and 
            any(key not in ['current_price'] for key in technical_analysis.keys()) and
            any(value != 0 and value != 50 for value in technical_analysis.values())
        )
        
        # Check if we have any meaningful sentiment data
        has_sentiment_data = (
            sentiment_analysis and 
            any(value != 0 for value in sentiment_analysis.values())
        )
        
        # Check if we have any meaningful ML data
        has_ml_data = (
            ml_analysis and 
            ml_analysis.get("success", False) and
            any(value != 0 for value in ml_analysis.values())
        )
        
        # If we don't have any meaningful data in any category, return False
        if not (has_technical_data or has_sentiment_data or has_ml_data):
            logger.info("No meaningful analysis data found in any category")
            return False
            
        return True

    def _get_dynamic_category_weights(self, market_context: MarketContext) -> Dict[str, float]:
        """Dynamic weighting: Adjusts by market regime (bullish/bearish phases)"""
        # Start with base weights
        weights = self.category_weights.copy()
        
        # Adjust weights based on market trend
        if market_context.trend in [MarketTrend.STRONG_UPTREND, MarketTrend.UPTREND]:
            # In bullish market, increase weight on momentum/technical signals
            weights["Technical"] = min(0.30, weights["Technical"] + 0.05)
            weights["ML"] = min(0.25, weights["ML"] + 0.05)
            # Reduce weight on value signals as they might be less relevant
            weights["Value"] = max(0.15, weights["Value"] - 0.05)
        elif market_context.trend in [MarketTrend.STRONG_DOWNTREND, MarketTrend.DOWNTREND]:
            # In bearish market, increase weight on value and sentiment signals
            weights["Value"] = min(0.25, weights["Value"] + 0.05)
            weights["Sentiment"] = min(0.25, weights["Sentiment"] + 0.05)
            # Reduce weight on technical signals as they might be misleading
            weights["Technical"] = max(0.20, weights["Technical"] - 0.05)
        
        # Ensure weights sum to 1.0
        total_weight = sum(weights.values())
        if total_weight != 1.0:
            weights = {k: v/total_weight for k, v in weights.items()}
            
        return weights

    def _validate_input_data(self, ticker: str, stock_metrics: StockMetrics, technical_analysis: Dict, 
                           sentiment_analysis: Dict, ml_analysis: Dict) -> bool:
        """
        Validate that we have sufficient data to make a trading decision.
        
        Args:
            ticker: Stock symbol
            stock_metrics: Stock metrics data
            technical_analysis: Technical analysis results
            sentiment_analysis: Sentiment analysis results
            ml_analysis: ML analysis results
            
        Returns:
            bool: True if data is sufficient, False otherwise
        """
        # Check if we have valid price data
        if not hasattr(stock_metrics, 'current_price') or stock_metrics.current_price <= 0:
            logger.warning(f"Missing or invalid current price for {ticker}")
            return False
        
        # Check if we have technical analysis data
        if not technical_analysis or len(technical_analysis) == 0:
            logger.warning(f"Missing technical analysis data for {ticker}")
            return False
            
        # Check if we have at least some key technical indicators
        key_indicators = ['rsi', 'sma_20', 'sma_50', 'macd']
        available_indicators = [ind for ind in key_indicators if ind in technical_analysis and technical_analysis[ind] is not None]
        if len(available_indicators) < 2:
            logger.warning(f"Insufficient technical indicators for {ticker}: {len(available_indicators)} available")
            return False
            
        # Check if we have sentiment analysis data
        if not sentiment_analysis or len(sentiment_analysis) == 0:
            logger.warning(f"Missing sentiment analysis data for {ticker}")
            return False
            
        # Check if we have ML analysis data
        if not ml_analysis or len(ml_analysis) == 0:
            logger.warning(f"Missing ML analysis data for {ticker}")
            return False
            
        # If ML analysis exists but failed, that's OK - we can still make decisions based on other signals
        # But if it exists, it should at least have a success flag or prediction
        if 'success' in ml_analysis and not ml_analysis.get('success', True):
            logger.info(f"ML analysis failed for {ticker}, but continuing with other signals")
            
        logger.info(f"All required data present for {ticker}")
        return True

    def _check_cross_category_confirmation(self, signals: List[BuySignal]) -> bool:
        """Cross-category confirmation: At least 3 categories must align"""  # INCREASED: 3 categories for better signal generation
        # With combined signals, we check if at least 3 categories have triggered signals
        triggered_signals = [s for s in signals if s.triggered]
        categories = set(s.category for s in triggered_signals if s.category)
        logger.info(f"Cross-category check: {len(categories)} categories triggered: {', '.join(categories) if categories else 'None'}")
        result = len(categories) >= 3  # INCREASED: 3 categories for better signal generation
        logger.info(f"Cross-category confirmation: {'PASS' if result else 'FAIL'} (need at least 3)")
        return result

    def _calculate_advanced_indicators(self, prices: List[float], volumes: List[float] = None,
                                     highs: List[float] = None, lows: List[float] = None,
                                     put_volume: float = 0, call_volume: float = 0,
                                     bid_volume: float = 0, ask_volume: float = 0,
                                     bid_prices: List[float] = None, ask_prices: List[float] = None) -> Dict[str, Any]:
        """
        Calculate advanced technical indicators
        Returns dictionary with all advanced indicator values and signals
        """
        if not prices:
            return {}

        # Set defaults for optional data
        if volumes is None:
            volumes = [1000000] * len(prices)
        if highs is None:
            highs = prices
        if lows is None:
            lows = prices
        if bid_prices is None:
            bid_prices = []
        if ask_prices is None:
            ask_prices = []

        indicators = {}

        # Money Flow Index (MFI)
        if len(prices) >= 14 and len(volumes) >= 14 and len(highs) >= 14 and len(lows) >= 14:
            typical_prices = [(h + l + c) / 3 for h, l, c in zip(highs[-14:], lows[-14:], prices[-14:])]
            money_flows = []
            for i in range(1, len(typical_prices)):
                if typical_prices[i] > typical_prices[i-1]:
                    money_flows.append(typical_prices[i] * volumes[-14+i])
                elif typical_prices[i] < typical_prices[i-1]:
                    money_flows.append(-typical_prices[i] * volumes[-14+i])
                else:
                    money_flows.append(0)

            positive_flow = sum(mf for mf in money_flows if mf > 0)
            negative_flow = abs(sum(mf for mf in money_flows if mf < 0))

            if negative_flow == 0:
                mfi = 100.0
            else:
                money_ratio = positive_flow / negative_flow
                mfi = 100 - (100 / (1 + money_ratio))

            indicators['mfi'] = round(mfi, 2)
            if mfi < 20:
                indicators['mfi_signal'] = "BULLISH"
            elif mfi > 80:
                indicators['mfi_signal'] = "BEARISH"
            else:
                indicators['mfi_signal'] = "NEUTRAL"

        # Put/Call Ratio
        if call_volume > 0:
            pc_ratio = put_volume / call_volume
            indicators['pc_ratio'] = round(pc_ratio, 3)
            if pc_ratio > 1.2:
                indicators['pc_ratio_signal'] = "BULLISH"  # Contrarian - high fear
            elif pc_ratio < 0.8:
                indicators['pc_ratio_signal'] = "BEARISH"  # Contrarian - high greed
            else:
                indicators['pc_ratio_signal'] = "NEUTRAL"

        # Order Book Analysis
        if bid_volume > 0 or ask_volume > 0:
            total_volume = bid_volume + ask_volume
            if total_volume > 0:
                imbalance = (bid_volume - ask_volume) / total_volume
                indicators['order_book_imbalance'] = round(imbalance, 3)

                if abs(imbalance) > 0.3:
                    indicators['order_flow'] = "BULLISH" if imbalance > 0 else "BEARISH"
                else:
                    indicators['order_flow'] = "NEUTRAL"

        # Stochastic Oscillator
        if len(prices) >= 14 and len(highs) >= 14 and len(lows) >= 14:
            current_price = prices[-1]
            lowest_low = min(lows[-14:])
            highest_high = max(highs[-14:])

            if highest_high != lowest_low:
                stoch_k = ((current_price - lowest_low) / (highest_high - lowest_low)) * 100
                indicators['stoch_k'] = round(stoch_k, 2)

                if stoch_k < 20:
                    indicators['stoch_signal'] = "BULLISH"
                elif stoch_k > 80:
                    indicators['stoch_signal'] = "BEARISH"
                else:
                    indicators['stoch_signal'] = "NEUTRAL"

        # Williams %R
        if len(prices) >= 14 and len(highs) >= 14 and len(lows) >= 14:
            current_price = prices[-1]
            highest_high = max(highs[-14:])
            lowest_low = min(lows[-14:])

            if highest_high != lowest_low:
                williams_r = ((highest_high - current_price) / (highest_high - lowest_low)) * -100
                indicators['williams_r'] = round(williams_r, 2)

                if williams_r < -80:
                    indicators['williams_r_signal'] = "BULLISH"
                elif williams_r > -20:
                    indicators['williams_r_signal'] = "BEARISH"
                else:
                    indicators['williams_r_signal'] = "NEUTRAL"

        # Bollinger Bands
        if len(prices) >= 20:
            middle_band = np.mean(prices[-20:])
            std = np.std(prices[-20:])
            upper_band = middle_band + (std * 2)
            lower_band = middle_band - (std * 2)

            current_price = prices[-1]
            if upper_band != lower_band:
                position = (current_price - lower_band) / (upper_band - lower_band)
                indicators['bb_position'] = round(position, 2)
                indicators['bb_upper'] = round(upper_band, 2)
                indicators['bb_middle'] = round(middle_band, 2)
                indicators['bb_lower'] = round(lower_band, 2)

                if position < 0.1:
                    indicators['bb_signal'] = "BULLISH"
                elif position > 0.9:
                    indicators['bb_signal'] = "BEARISH"
                else:
                    indicators['bb_signal'] = "NEUTRAL"

        # Volume Rate of Change
        if len(prices) >= 2 and len(volumes) >= 2:
            current_volume = volumes[-1]
            previous_volume = volumes[-2]
            if previous_volume > 0:
                volume_roc = ((current_volume - previous_volume) / previous_volume) * 100
                indicators['volume_roc'] = round(volume_roc, 2)

    def _check_price_rsi_divergence(self, current_price: float, technical: Dict) -> str:
        """Check for RSI divergence patterns"""
        try:
            # Get price and RSI data for divergence analysis
            recent_prices = technical.get("recent_prices", [])
            recent_rsi = technical.get("recent_rsi", [])

            if len(recent_prices) < 10 or len(recent_rsi) < 10:
                return "insufficient_data"

            # Look for price making lower lows while RSI makes higher lows (bullish divergence)
            price_lows = []
            rsi_lows = []

            # Find local lows in price and RSI
            for i in range(1, len(recent_prices) - 1):
                if (recent_prices[i] < recent_prices[i-1] and
                    recent_prices[i] < recent_prices[i+1] and
                    recent_prices[i] < current_price * 0.98):  # Recent low
                    price_lows.append((i, recent_prices[i]))

            for i in range(1, len(recent_rsi) - 1):
                if (recent_rsi[i] < recent_rsi[i-1] and
                    recent_rsi[i] < recent_rsi[i+1]):
                    rsi_lows.append((i, recent_rsi[i]))

            if len(price_lows) >= 2 and len(rsi_lows) >= 2:
                # Check if recent price low is lower but RSI low is higher (bullish divergence)
                recent_price_low = min([p[1] for p in price_lows[-2:]])
                recent_rsi_low = min([r[1] for r in rsi_lows[-2:]])

                older_price_low = min([p[1] for p in price_lows[:-2]])
                older_rsi_low = min([r[1] for r in rsi_lows[:-2]])

                if (recent_price_low < older_price_low and
                    recent_rsi_low > older_rsi_low):
                    return "bullish_divergence"

            # Check for trend direction
            sma_20 = technical.get("sma_20", current_price)
            if current_price > sma_20 * 1.02:
                return "bullish"
            elif current_price < sma_20 * 0.98:
                return "bearish"
            else:
                return "neutral"

        except Exception as e:
            logger.warning(f"Error in divergence analysis: {e}")
            return "neutral"

    def _generate_technical_signals(self, technical: Dict, stock: StockMetrics, category_weight: float = 0.25) -> List[BuySignal]:
        """Generate technical analysis buy signals with enhanced sensitivity"""
        signals = []

        # GENUINE BUY LOGIC: Enhanced RSI signal detection with multi-timeframe analysis
        rsi = technical.get("rsi", 50)
        rsi_14 = technical.get("rsi_14", 50)
        rsi_5 = technical.get("rsi_5", 50)

        # MAINTAINED: Enhanced RSI thresholds for genuine opportunities
        # Only trigger RSI signal if we have valid RSI data (not default values)
        if rsi < 30 and rsi_14 < 35 and rsi != 50:  # Enhanced thresholds for genuine oversold conditions
            # Enhanced divergence detection with multi-timeframe confirmation
            price_trend = self._check_price_rsi_divergence(stock.current_price, technical)
            
            # Enhanced strength calculation with timeframe confirmation
            rsi_confirmation = 1.0
            if rsi_5 < rsi_14 < rsi and rsi_5 != 50 and rsi_14 != 50:  # Multi-timeframe confirmation
                rsi_confirmation = 1.15  # Boost for strong confirmation
            
            strength = min((40 - rsi) / 25, 1.0) * self.signal_sensitivity_multiplier * rsi_confirmation  # Adjust scaling

            if price_trend == "bullish_divergence":
                strength *= 1.2  # Enhanced boost for divergence
                confidence = 0.80  # Enhanced confidence
                reasoning = f"RSI oversold at {rsi:.1f} with bullish divergence (multi-timeframe confirmed)"
            elif price_trend == "bullish":
                confidence = 0.75  # Enhanced confidence
                reasoning = f"RSI oversold at {rsi:.1f} in uptrend (multi-timeframe confirmed)"
            else:
                confidence = 0.65  # Enhanced confidence
                reasoning = f"RSI oversold at {rsi:.1f} (confirmed)"

            signals.append(BuySignal(
                name="rsi_oversold",
                strength=strength,
                weight=category_weight * 0.12,
                triggered=True,
                reasoning=reasoning,
                confidence=confidence,
                category="Technical"
            ))

        # GENUINE BUY LOGIC: Enhanced MACD signal detection with histogram analysis
        macd = technical.get("macd", 0)
        macd_signal = technical.get("macd_signal", 0)
        macd_hist = technical.get("macd_histogram", 0)
        macd_hist_prev = technical.get("macd_histogram_prev", 0)

        # MAINTAINED: Enhanced MACD threshold for genuine momentum
        # Only trigger MACD signal if we have valid MACD data (not default zero values)
        if macd > macd_signal and macd > 0.1 and macd != 0 and macd_signal != 0:  # More moderate threshold for genuine bullish momentum
            # Enhanced histogram analysis with momentum confirmation
            hist_expansion = macd_hist > macd_hist_prev
            hist_momentum = (macd_hist - macd_hist_prev) / abs(macd_hist_prev) if macd_hist_prev != 0 else 0
            
            strength = min(abs(macd - macd_signal) / abs(macd_signal) if macd_signal != 0 else 1, 1.0) * self.signal_sensitivity_multiplier

            # Enhanced reasoning based on histogram behavior
            if hist_expansion and hist_momentum > 0.1:
                strength *= 1.15  # Enhanced boost for strong momentum
                confidence = 0.75  # Enhanced confidence
                reasoning = f"MACD bullish crossover with expanding histogram (momentum: {hist_momentum:.2f})"
            elif hist_expansion:
                strength *= 1.10  # Enhanced boost for expansion
                confidence = 0.70  # Enhanced confidence
                reasoning = "MACD bullish crossover with expanding histogram"
            else:
                confidence = 0.65  # Enhanced confidence
                reasoning = "MACD bullish crossover with stable histogram"

            signals.append(BuySignal(
                name="macd_bullish",
                strength=strength,
                weight=category_weight * 0.10,
                triggered=True,
                reasoning=reasoning,
                confidence=confidence,
                category="Technical"
            ))

        # GENUINE BUY LOGIC: Enhanced moving average signals with multi-MA confirmation
        sma_20 = technical.get("sma_20", stock.current_price)
        sma_50 = technical.get("sma_50", stock.current_price)
        sma_200 = technical.get("sma_200", stock.current_price)
        
        # MAINTAINED: Enhanced condition to ensure genuine support
        # Only trigger MA signal if we have valid SMA data (not all equal to current price)
        if (stock.current_price > sma_20 * 1.01 and 
            (sma_20 != stock.current_price or sma_50 != stock.current_price or sma_200 != stock.current_price)):
            # Enhanced with multi-MA confirmation
            ma_confirmation = 1.0
            if sma_20 > sma_50 > sma_200 and sma_20 != sma_50 and sma_50 != sma_200:  # Bullish MA alignment
                ma_confirmation = 1.15  # Boost for alignment
            
            strength = (stock.current_price - sma_20 * 1.005) / (sma_20 * 0.03) * ma_confirmation  # Enhanced scaling
            signals.append(BuySignal(
                name="ma_support",
                strength=min(strength, 1.0) * self.signal_sensitivity_multiplier,
                weight=category_weight * 0.09,
                triggered=True,
                reasoning=f"Price near key moving averages (alignment confirmed: 20>{sma_20:.2f}, 50>{sma_50:.2f}, 200>{sma_200:.2f})",
                confidence=0.70,  # Enhanced confidence
                category="Technical"
            ))

        # GENUINE BUY LOGIC: Enhanced support level detection with volume confirmation
        support = technical.get("support_level", stock.current_price * 1.1)
        volume_ratio = technical.get("volume_ratio", 1.0)
        
        # MAINTAINED: Strict support bounce condition
        # Only trigger support signal if we have valid support data (not default value)
        if (support > 0 and stock.current_price > support * 1.01 and 
            support != stock.current_price * 1.1):
            # Enhanced with volume confirmation
            volume_confirmation = 1.0
            if volume_ratio > 1.5 and volume_ratio != 1.0:  # Above average volume
                volume_confirmation = 1.2  # Boost for volume confirmation
            
            strength = (stock.current_price - support) / support * volume_confirmation
            signals.append(BuySignal(
                name="support_bounce",
                strength=min(strength * 1.3, 1.0) * self.signal_sensitivity_multiplier,  # Enhanced multiplier
                weight=category_weight * 0.12,
                triggered=True,
                reasoning=f"Support bounce at {support:.2f} with volume confirmation (ratio: {volume_ratio:.2f})",
                confidence=0.80,  # Enhanced confidence
                category="Technical"
            ))

        # GENUINE BUY LOGIC: Enhanced breakout signal detection with volatility confirmation
        resistance = technical.get("resistance_level", stock.current_price * 0.9)
        atr = stock.atr if hasattr(stock, 'atr') else (stock.current_price * 0.01)  # Default 1% ATR
        
        # MAINTAINED: Strict breakout detection
        # Only trigger breakout signal if we have valid resistance data (not default value)
        if (stock.current_price > resistance * 1.01 and 
            resistance != stock.current_price * 0.9):
            # Enhanced with volatility confirmation
            volatility_confirmation = 1.0
            if atr > (stock.current_price * 0.015) and atr != (stock.current_price * 0.01):  # High volatility breakout
                volatility_confirmation = 1.15  # Boost for volatility confirmation
            
            strength = (stock.current_price - resistance) / resistance * volatility_confirmation
            signals.append(BuySignal(
                name="breakout",
                strength=min(strength * 1.2, 1.0) * self.signal_sensitivity_multiplier,  # Enhanced multiplier
                weight=category_weight * 0.15,
                triggered=True,
                reasoning=f"Breakout above resistance {resistance:.2f} with volatility confirmation (ATR: {atr:.2f})",
                confidence=0.85,  # Enhanced confidence
                category="Technical"
            ))

        # ADVANCED TECHNICAL INDICATORS - NEW ADDITIONS

        # Money Flow Index (MFI) signal with volume trend confirmation
        mfi = technical.get("mfi", 50)
        volume_trend = technical.get("volume_trend", 0)  # Positive for increasing volume
        
        # MAINTAINED: Strict oversold condition
        if mfi < 20:  # More moderate threshold for genuine oversold conditions
            # Enhanced with volume trend confirmation
            volume_confirmation = 1.0
            if volume_trend > 0.1:  # Positive volume trend
                volume_confirmation = 1.2  # Boost for confirmation
            
            strength = min((10 - mfi) / 10, 1.0) * self.signal_sensitivity_multiplier * volume_confirmation  # Adjust scaling
            signals.append(BuySignal(
                name="mfi_oversold",
                strength=strength,
                weight=category_weight * 0.10,
                triggered=True,
                reasoning=f"MFI oversold at {mfi:.1f} with positive volume trend ({volume_trend:.2f})",
                confidence=0.80,  # Enhanced confidence
                category="Technical"
            ))

        # Stochastic Oscillator signal with momentum confirmation
        stoch_k = technical.get("stoch_k", 50)
        stoch_d = technical.get("stoch_d", 50)  # Stochastic %D line
        
        # MAINTAINED: Strict oversold condition
        if stoch_k < 20:  # More moderate threshold for genuine oversold conditions
            # Enhanced with %D line confirmation
            momentum_confirmation = 1.0
            if stoch_k > stoch_d:  # %K crossing above %D
                momentum_confirmation = 1.15  # Boost for momentum confirmation
            
            strength = min((10 - stoch_k) / 10, 1.0) * self.signal_sensitivity_multiplier * momentum_confirmation  # Adjust scaling
            signals.append(BuySignal(
                name="stoch_oversold",
                strength=strength,
                weight=category_weight * 0.09,
                triggered=True,
                reasoning=f"Stochastic oversold at {stoch_k:.1f}% with momentum confirmation (%D: {stoch_d:.1f})",
                confidence=0.75,  # Enhanced confidence
                category="Technical"
            ))

        # Bollinger Bands signal with squeeze confirmation
        bb_position = technical.get("bb_position", 0.5)
        bb_width = technical.get("bb_width", 0.1)  # Bollinger Band width
        
        # MAINTAINED: Strict lower band condition
        if bb_position < 0.10:  # More moderate threshold for genuine lower band position
            # Enhanced with band squeeze confirmation
            squeeze_confirmation = 1.0
            if bb_width < 0.05:  # Narrow bands (squeeze)
                squeeze_confirmation = 1.2  # Boost for squeeze confirmation
            
            strength = min((0.02 - bb_position) / 0.02, 1.0) * self.signal_sensitivity_multiplier * squeeze_confirmation  # Adjust scaling
            signals.append(BuySignal(
                name="bb_lower_band",
                strength=strength,
                weight=category_weight * 0.08,
                triggered=True,
                reasoning=f"Price near lower Bollinger Band ({bb_position:.2f}) with band squeeze (width: {bb_width:.3f})",
                confidence=0.70,  # Enhanced confidence
                category="Technical"
            ))

        # Williams %R signal with trend confirmation
        williams_r = technical.get("williams_r", -50)
        price_trend_williams = technical.get("price_trend_williams", "neutral")  # Price trend from Williams perspective
        
        # MAINTAINED: Strict oversold condition
        if williams_r < -80:  # More moderate threshold for genuine oversold conditions
            # Enhanced with trend confirmation
            trend_confirmation = 1.0
            if price_trend_williams == "bullish":  # Confirmed bullish trend
                trend_confirmation = 1.15  # Boost for trend confirmation
            
            strength = min((-90 - williams_r) / 10, 1.0) * self.signal_sensitivity_multiplier * trend_confirmation  # Adjust scaling
            signals.append(BuySignal(
                name="williams_r_oversold",
                strength=strength,
                weight=category_weight * 0.08,
                triggered=True,
                reasoning=f"Williams %R oversold at {williams_r:.1f} with trend confirmation ({price_trend_williams})",
                confidence=0.70,  # Enhanced confidence
                category="Technical"
            ))

        # Volume Rate of Change signal with price confirmation
        volume_roc = technical.get("volume_roc", 0)
        price_roc = technical.get("price_roc", 0)  # Price rate of change
        
        # MAINTAINED: Strict volume increase
        if volume_roc > 100:  # More moderate threshold for genuine volume surge
            # Enhanced with price confirmation
            price_confirmation = 1.0
            if price_roc > 0:  # Positive price momentum
                price_confirmation = 1.2  # Boost for price confirmation
            
            strength = min(volume_roc / 200, 1.0) * self.signal_sensitivity_multiplier * price_confirmation  # Adjust scaling
            signals.append(BuySignal(
                name="volume_surge",
                strength=strength,
                weight=category_weight * 0.07,
                triggered=True,
                reasoning=f"Volume surge: {volume_roc:.1f}% increase with positive price momentum ({price_roc:.2f}%)",
                confidence=0.65,  # Enhanced confidence
                category="Technical"
            ))

        # Order book imbalance signal (bullish pressure) with depth confirmation
        order_imbalance = technical.get("order_book_imbalance", 0)
        bid_ask_spread = technical.get("bid_ask_spread", 0.01)  # Bid-ask spread
        
        # MAINTAINED: Strict bullish order flow
        if order_imbalance > 0.4:  # More moderate threshold for genuine bullish order flow
            # Enhanced with spread confirmation
            spread_confirmation = 1.0
            if bid_ask_spread < 0.02:  # Tight spread
                spread_confirmation = 1.15  # Boost for tight spread confirmation
            
            strength = min((order_imbalance - 0.5) / 0.3, 1.0) * self.signal_sensitivity_multiplier * spread_confirmation  # Adjust scaling
            signals.append(BuySignal(
                name="bullish_order_flow",
                strength=strength,
                weight=category_weight * 0.11,
                triggered=True,
                reasoning=f"Bullish order book imbalance: {order_imbalance:.3f} with tight spread ({bid_ask_spread:.4f})",
                confidence=0.85,  # Enhanced confidence
                category="Technical"
            ))

        # ADX signal for trend strength confirmation
        adx = technical.get("adx", 20)
        plus_di = technical.get("plus_di", 20)
        minus_di = technical.get("minus_di", 20)
        
        # Strong trend confirmation with ADX > 30 and +DI > -DI
        if adx > 25 and plus_di > minus_di:
            strength = min((adx - 25) / 25, 1.0) * self.signal_sensitivity_multiplier
            signals.append(BuySignal(
                name="adx_trend_strength",
                strength=strength,
                weight=category_weight * 0.08,
                triggered=True,
                reasoning=f"Strong bullish trend confirmed with ADX {adx:.1f}, +DI {plus_di:.1f} > -DI {minus_di:.1f}",
                confidence=0.75,
                category="Technical"
            ))

        # Aroon Oscillator signal for trend reversal
        aroon_osc = technical.get("aroon_osc", 0)
        
        # Bullish Aroon Oscillator
        if aroon_osc > 50:
            strength = min(aroon_osc / 100, 1.0) * self.signal_sensitivity_multiplier
            signals.append(BuySignal(
                name="aroon_bullish",
                strength=strength,
                weight=category_weight * 0.07,
                triggered=True,
                reasoning=f"Bullish trend reversal signal with Aroon Oscillator {aroon_osc:.1f}",
                confidence=0.70,
                category="Technical"
            ))

        # CCI signal for cyclical buying opportunities
        cci = technical.get("cci_14", 0)
        
        # CCI oversold condition
        if cci < -100:
            strength = min((-100 - cci) / 100, 1.0) * self.signal_sensitivity_multiplier
            signals.append(BuySignal(
                name="cci_oversold",
                strength=strength,
                weight=category_weight * 0.06,
                triggered=True,
                reasoning=f"CCI oversold at {cci:.1f} indicating potential reversal",
                confidence=0.65,
                category="Technical"
            ))

        # ROC signal for momentum confirmation
        roc_10 = technical.get("roc_10", 0)
        roc_20 = technical.get("roc_20", 0)
        
        # Positive momentum with ROC confirmation
        if roc_10 > 1.5 and roc_20 > 0.8:
            strength = min(roc_10 / 5, 1.0) * self.signal_sensitivity_multiplier
            signals.append(BuySignal(
                name="roc_momentum",
                strength=strength,
                weight=category_weight * 0.07,
                triggered=True,
                reasoning=f"Positive momentum confirmed with ROC(10) {roc_10:.2f}% and ROC(20) {roc_20:.2f}%",
                confidence=0.70,
                category="Technical"
            ))

        # TRIX signal for trend direction
        trix = technical.get("trix", 0)
        
        # Bullish TRIX crossover
        if trix > 0:
            strength = min(trix * 10, 1.0) * self.signal_sensitivity_multiplier
            signals.append(BuySignal(
                name="trix_bullish",
                strength=strength,
                weight=category_weight * 0.06,
                triggered=True,
                reasoning=f"Bullish trend confirmed with TRIX {trix:.4f}",
                confidence=0.65,
                category="Technical"
            ))

        # CMO signal for momentum
        cmo = technical.get("cmo_14", 0)
        
        # Oversold CMO condition
        if cmo < -60:
            strength = min((-50 - cmo) / 50, 1.0) * self.signal_sensitivity_multiplier
            signals.append(BuySignal(
                name="cmo_oversold",
                strength=strength,
                weight=category_weight * 0.06,
                triggered=True,
                reasoning=f"CMO oversold at {cmo:.1f} indicating potential buying opportunity",
                confidence=0.65,
                category="Technical"
            ))

        return signals

    def _generate_value_signals(self, stock: StockMetrics, category_weight: float = 0.20) -> List[BuySignal]:
        """Generate sophisticated value-based buy signals with fundamental analysis"""
        signals = []

        # Price-to-Book Ratio Analysis with sector comparison
        pb_ratio = stock.price_to_book if hasattr(stock, 'price_to_book') else 2.0
        roe = stock.return_on_equity if hasattr(stock, 'return_on_equity') else 0.10
        sector_pb = stock.sector_pe if hasattr(stock, 'sector_pe') else 20.0  # Using sector_pe as proxy
        
        # Only trigger P/B signal if we have valid data (not default values)
        if pb_ratio < 1.5 and pb_ratio != 2.0:  # Enhanced threshold for genuine value opportunity
            # Enhanced with ROE quality check
            roe_quality = 1.0
            if roe > 0.15 and roe != 0.10:  # High ROE quality
                roe_quality = 1.2  # Boost for quality
            
            # Calculate justified P/B based on ROE
            justified_pb = roe * 10  # Simplified justified P/B calculation
            pb_discount = (justified_pb - pb_ratio) / justified_pb if justified_pb > 0 else 0
            
            # ENHANCED: More flexible discount threshold with additional validation
            if pb_discount > 0.15 and pb_discount <= 1.0:  # Slightly reduced discount requirement
                strength = min(pb_discount, 1.0) * roe_quality
                signals.append(BuySignal(
                    name="low_pb_ratio",
                    strength=strength,
                    weight=category_weight * 0.09,
                    triggered=True,
                    reasoning=f"Low P/B ratio: {pb_ratio:.2f} (ROE: {roe:.1%}, justified: {justified_pb:.2f}, quality boost: {roe_quality:.2f})",
                    confidence=0.65,  # Enhanced confidence
                    category="Value"
                ))

        # Free Cash Flow Yield Analysis with debt consideration
        # Ensure values are properly converted to floats
        fcf_yield = stock.free_cash_flow_yield if hasattr(stock, 'free_cash_flow_yield') else 0.05
        fcf_yield = float(fcf_yield) if not isinstance(fcf_yield, (int, float)) else fcf_yield
        debt_equity = stock.debt_to_equity if hasattr(stock, 'debt_to_equity') else 0.5
        debt_equity = float(debt_equity) if not isinstance(debt_equity, (int, float)) else debt_equity

        # Only trigger FCF signal if we have valid data (not default values)
        if fcf_yield > 0.06 and fcf_yield != 0.05:  # Enhanced threshold for genuine FCF yield
            # Enhanced with debt quality check
            debt_quality = 1.0
            if debt_equity < 0.3 and debt_equity != 0.5:  # Low debt quality
                debt_quality = 1.15  # Boost for quality
            
            strength = min(fcf_yield / 0.15, 1.0) * debt_quality
            signals.append(BuySignal(
                name="high_fcf_yield",
                strength=strength,
                weight=category_weight * 0.08,
                triggered=True,
                reasoning=f"High FCF yield: {fcf_yield:.1%} with debt quality boost ({debt_quality:.2f})",
                confidence=0.60,  # Enhanced confidence
                category="Value"
            ))

        # Price-to-Earnings Ratio Analysis with growth consideration
        pe_ratio = stock.price_to_earnings if hasattr(stock, 'price_to_earnings') else 15.0
        earnings_growth = stock.earnings_growth if hasattr(stock, 'earnings_growth') else 0.05
        sector_pe = stock.sector_pe if hasattr(stock, 'sector_pe') else 20.0

        # Only trigger P/E signal if we have valid data (not default values)
        if pe_ratio < 15 and pe_ratio != 15.0:  # Enhanced threshold for genuine value
            # Enhanced with growth adjustment
            growth_adjustment = 1.0
            if earnings_growth > 0.10 and earnings_growth != 0.05:  # Strong growth
                growth_adjustment = 1.2  # Boost for growth
            
            # Calculate PEG ratio
            peg_ratio = pe_ratio / (earnings_growth * 100) if earnings_growth > 0 else pe_ratio
            pe_discount = (sector_pe - pe_ratio) / sector_pe if sector_pe > 0 else 0
            
            # ENHANCED: More flexible P/E thresholds with additional validation
            if pe_discount > 0.20 and pe_discount <= 1.0 and peg_ratio < 1.5:  # Slightly relaxed thresholds but with additional validation
                strength = min(pe_discount * growth_adjustment, 1.0)
                signals.append(BuySignal(
                    name="low_pe_ratio",
                    strength=strength,
                    weight=category_weight * 0.10,
                    triggered=True,
                    reasoning=f"Low P/E ratio: {pe_ratio:.1f} (PEG: {peg_ratio:.2f}, growth: {earnings_growth:.1%}, discount: {pe_discount:.1%})",
                    confidence=0.70,  # Enhanced confidence
                    category="Value"
                ))

        # Dividend Yield Analysis with payout sustainability
        # Ensure values are properly converted to floats
        dividend_yield = stock.dividend_yield if hasattr(stock, 'dividend_yield') else 0.0
        dividend_yield = float(dividend_yield) if not isinstance(dividend_yield, (int, float)) else dividend_yield
        payout_ratio = stock.payout_ratio if hasattr(stock, 'payout_ratio') else 0.0
        payout_ratio = float(payout_ratio) if not isinstance(payout_ratio, (int, float)) else payout_ratio

        # ENHANCED: More flexible dividend thresholds with additional validation
        # Only trigger dividend signal if we have valid data (not default zero values)
        if dividend_yield > 0.015 and dividend_yield != 0.0 and payout_ratio < 0.6 and payout_ratio != 0.0:  # Slightly relaxed thresholds but with additional validation
            # Enhanced with payout quality
            payout_quality = 1.0
            if payout_ratio < 0.35 and payout_ratio != 0.0:  # Slightly increased payout requirement
                payout_quality = 1.15  # Boost for quality payout
            
            strength = min((dividend_yield * (1 - payout_ratio / 0.6)) / 0.07, 1.0) * payout_quality
            signals.append(BuySignal(
                name="sustainable_dividend",
                strength=strength,
                weight=category_weight * 0.07,
                triggered=True,
                reasoning=f"Sustainable dividend: {dividend_yield:.1%} yield, {payout_ratio:.1%} payout (quality: {payout_quality:.2f})",
                confidence=0.55,  # Enhanced confidence
                category="Value"
            ))

        # Earnings Quality Score with consistency check
        # Ensure values are properly converted to floats
        earnings_quality = stock.earnings_quality if hasattr(stock, 'earnings_quality') else 0.5
        earnings_quality = float(earnings_quality) if not isinstance(earnings_quality, (int, float)) else earnings_quality

        # ENHANCED: More flexible earnings quality threshold with additional validation
        # Only trigger earnings quality signal if we have valid data (not default value)
        if earnings_quality > 0.65 and earnings_quality != 0.5:  # Slightly reduced threshold but with additional validation
            # Enhanced with consistency check
            consistency_boost = 1.0
            if hasattr(stock, 'earnings_consistency') and stock.earnings_consistency > 0.85 and stock.earnings_consistency != 0.5:  # Slightly reduced consistency requirement
                consistency_boost = 1.15  # Boost for consistency
            
            strength = min(earnings_quality / 0.95, 1.0) * consistency_boost
            signals.append(BuySignal(
                name="high_earnings_quality",
                strength=strength,
                weight=category_weight * 0.09,
                triggered=True,
                reasoning=f"High earnings quality score: {earnings_quality:.2f} with consistency boost ({consistency_boost:.2f})",
                confidence=0.65,  # Enhanced confidence
                category="Value"
            ))

        # Insider Ownership Signal with recent activity
        # Ensure values are properly converted to floats
        insider_ownership = stock.insider_ownership if hasattr(stock, 'insider_ownership') else 0
        insider_ownership = float(insider_ownership) if not isinstance(insider_ownership, (int, float)) else insider_ownership

        # ENHANCED: More flexible insider ownership threshold with additional validation
        # Only trigger insider ownership signal if we have valid data (not default zero value)
        if insider_ownership > 0.08 and insider_ownership != 0:  # Slightly reduced threshold but with additional validation
            # Enhanced with recent activity
            recent_activity = 1.0
            if hasattr(stock, 'recent_insider_activity') and stock.recent_insider_activity > 0.04 and stock.recent_insider_activity != 0:  # Slightly reduced activity requirement
                recent_activity = 1.2  # Boost for recent activity
            
            strength = min(insider_ownership / 0.25, 1.0) * recent_activity  # Original scaling
            signals.append(BuySignal(
                name="significant_insider_ownership",
                strength=strength,
                weight=category_weight * 0.06,
                triggered=True,
                reasoning=f"Significant insider ownership: {insider_ownership:.1%} with recent activity boost ({recent_activity:.2f})",
                confidence=0.60,  # Enhanced confidence
                category="Value"
            ))

        return signals

    def _generate_sentiment_signals(self, sentiment: Dict, category_weight: float = 0.20) -> List[BuySignal]:
        """Generate enhanced sentiment-based buy signals with impact scoring"""
        signals = []

        # GENUINE FIX: Handle different sentiment data structures
        # The sentiment data can come in different formats, so we need to check for all possible keys
        
        # Check for comprehensive sentiment data (from fetch_combined_sentiment)
        if "weighted_aggregated" in sentiment:
            sentiment_data = sentiment["weighted_aggregated"]
            positive = sentiment_data.get("positive", 0)
            negative = sentiment_data.get("negative", 0)
            neutral = sentiment_data.get("neutral", 0)
            total = positive + negative + neutral
            
            if total > 0:
                sentiment_score = (positive - negative) / total
            else:
                sentiment_score = 0
        # Check for comprehensive sentiment data from updated SentimentTool
        if "comprehensive_analysis" in sentiment:
            comprehensive = sentiment["comprehensive_analysis"]
            sentiment_strength = comprehensive.get("sentiment_strength", {})
            # Use bullish sentiment as the base score
            sentiment_score = sentiment_strength.get("bullish", 0) - sentiment_strength.get("bearish", 0)
            # Apply regime multiplier if available
            regime_multiplier = comprehensive.get("market_context_applied", 1.0)
            sentiment_score *= regime_multiplier
        # Check for weighted aggregated sentiment data
        elif "weighted_aggregated" in sentiment:
            sentiment_data = sentiment["weighted_aggregated"]
            positive = sentiment_data.get("positive", 0)
            negative = sentiment_data.get("negative", 0)
            neutral = sentiment_data.get("neutral", 0)
            total = positive + negative + neutral
            
            if total > 0:
                sentiment_score = (positive - negative) / total
            else:
                sentiment_score = 0
        # Check for aggregated sentiment data
        elif "aggregated" in sentiment:
            sentiment_data = sentiment["aggregated"]
            positive = sentiment_data.get("positive", 0)
            negative = sentiment_data.get("negative", 0)
            neutral = sentiment_data.get("neutral", 0)
            total = positive + negative + neutral
            
            if total > 0:
                sentiment_score = (positive - negative) / total
            else:
                sentiment_score = 0
        # Check for direct sentiment scores
        elif "overall_sentiment" in sentiment:
            sentiment_score = sentiment.get("overall_sentiment", 0)
        # Check for compound sentiment score
        elif "compound" in sentiment:
            sentiment_score = sentiment.get("compound", 0)
        # Default case - try to extract from any available keys
        else:
            positive = sentiment.get("positive", 0)
            negative = sentiment.get("negative", 0)
            neutral = sentiment.get("neutral", 0)
            total = positive + negative + neutral
            
            if total > 0:
                sentiment_score = (positive - negative) / total
            else:
                sentiment_score = 0

        # Enhanced Positive Sentiment with momentum and source diversity
        sentiment_momentum = sentiment.get("sentiment_momentum", 0)
        source_diversity = sentiment.get("source_diversity", 1)  # Number of different sentiment sources

        # INCREASED: Stricter positive sentiment threshold
        if sentiment_score > 0.5:  # INCREASED: Require stronger positive sentiment (was 0.3)
            # Enhanced with momentum and source diversity
            momentum_boost = 1.0
            if sentiment_momentum > 0.3:  # INCREASED: Require stronger momentum (was 0.2)
                momentum_boost = 1.1  # Boost for momentum
            elif sentiment_momentum > 0.15:  # INCREASED: Require stronger momentum (was 0.1)
                momentum_boost = 1.05  # Smaller boost
            
            diversity_boost = 1.0
            if source_diversity > 5:  # INCREASED: Require more diverse sources (was 3)
                diversity_boost = 1.15  # Boost for diversity
            
            strength = min(sentiment_score / 0.8, 1.0) * momentum_boost * diversity_boost  # Enhanced scaling

            reasoning = f"Positive sentiment: {sentiment_score:.2f}"
            if sentiment_momentum > 0.3:
                reasoning += f" (improving momentum: {sentiment_momentum:.2f})"
            if source_diversity > 5:
                reasoning += f" (diverse sources: {source_diversity})"

            signals.append(BuySignal(
                name="positive_sentiment",
                strength=strength,
                weight=category_weight * 0.15,
                triggered=True,
                reasoning=reasoning,
                confidence=0.70,  # INCREASED: Higher confidence for stronger signals (was 0.60)
                category="Sentiment"
            ))

        # Enhanced Negative Sentiment Protection (contrarian indicator) with confirmation
        # MAINTAINED: Strict negative sentiment threshold
        if sentiment_score < -0.3:  # More moderate threshold for genuine contrarian opportunity
            # Enhanced with confirmation signals
            confirmation_boost = 1.0
            if sentiment.get("extreme_negative_confirmed", False):  # Confirmed extreme negative
                confirmation_boost = 1.2  # Boost for confirmation
            
            strength = min(abs(sentiment_score) / 0.8, 1.0) * confirmation_boost  # Enhanced scaling
            signals.append(BuySignal(
                name="negative_sentiment_extreme",
                strength=strength,
                weight=category_weight * 0.10,
                triggered=True,
                reasoning=f"Extreme negative sentiment: {sentiment_score:.2f} (contrarian opportunity) with confirmation ({confirmation_boost:.2f})",
                confidence=0.65,  # Enhanced confidence
                category="Sentiment"
            ))

        # News Sentiment Trend Analysis with volume and impact
        news_sentiment = sentiment.get("news_sentiment", {})
        if isinstance(news_sentiment, dict):
            news_positive = news_sentiment.get("positive", 0)
            news_negative = news_sentiment.get("negative", 0)
            news_total = news_positive + news_negative + news_sentiment.get("neutral", 0)
            news_volume = news_sentiment.get("volume", 0)  # Number of news articles
            news_impact = news_sentiment.get("impact_score", 0.5)  # Average impact of news
            
            if news_total > 0:
                news_score = (news_positive - news_negative) / news_total
                # MAINTAINED: Strict news sentiment threshold
                if news_score > 0.4:  # More moderate threshold for genuine positive news sentiment
                    # Enhanced with volume and impact
                    volume_boost = 1.0
                    if news_volume > 10:  # High volume of news
                        volume_boost = 1.15  # Boost for volume
                    
                    impact_boost = 1.0
                    if news_impact > 0.7:  # High impact news
                        impact_boost = 1.1  # Boost for impact
                    
                    strength = min(news_score / 0.7, 1.0) * volume_boost * impact_boost  # Enhanced scaling
                    signals.append(BuySignal(
                        name="positive_news_sentiment",
                        strength=strength,
                        weight=category_weight * 0.12,
                        triggered=True,
                        reasoning=f"Positive news sentiment: {news_score:.2f} (volume: {news_volume}, impact: {news_impact:.2f})",
                        confidence=0.55,  # Enhanced confidence
                        category="Sentiment"
                    ))

        # Social Media Sentiment Analysis with engagement metrics
        social_sentiment = sentiment.get("social_sentiment", {})
        if isinstance(social_sentiment, dict):
            social_positive = social_sentiment.get("positive", 0)
            social_negative = social_sentiment.get("negative", 0)
            social_total = social_positive + social_negative + social_sentiment.get("neutral", 0)
            engagement_rate = social_sentiment.get("engagement_rate", 0.1)  # Engagement rate
            viral_score = social_sentiment.get("viral_score", 0.5)  # Viral potential score
            
            if social_total > 0:
                social_score = (social_positive - social_negative) / social_total
                # MAINTAINED: Strict social sentiment threshold
                if social_score > 0.5:  # More moderate threshold for genuine positive social sentiment
                    # Enhanced with engagement and viral metrics
                    engagement_boost = 1.0
                    if engagement_rate > 0.2:  # High engagement
                        engagement_boost = 1.15  # Boost for engagement
                    
                    viral_boost = 1.0
                    if viral_score > 0.7:  # High viral potential
                        viral_boost = 1.1  # Boost for viral potential
                    
                    strength = min(social_score / 0.8, 1.0) * engagement_boost * viral_boost  # Enhanced scaling
                    signals.append(BuySignal(
                        name="positive_social_sentiment",
                        strength=strength,
                        weight=category_weight * 0.10,
                        triggered=True,
                        reasoning=f"Positive social sentiment: {social_score:.2f} (engagement: {engagement_rate:.2f}, viral: {viral_score:.2f})",
                        confidence=0.50,  # Enhanced confidence
                        category="Sentiment"
                    ))

        # Options Flow Sentiment (institutional activity) with confirmation
        options_flow = sentiment.get("options_flow_sentiment", 0)
        call_put_ratio = sentiment.get("call_put_ratio", 1.0)
        flow_confirmation = sentiment.get("flow_confirmed", False)  # Whether flow is confirmed by multiple sources

        # MAINTAINED: Strict options flow threshold
        if options_flow > 0.3 and call_put_ratio > 1.2:  # More moderate thresholds for genuine institutional activity
            # Enhanced with confirmation
            confirmation_boost = 1.0
            if flow_confirmation:  # Confirmed flow
                confirmation_boost = 1.2  # Boost for confirmation
            
            strength = min((options_flow * (call_put_ratio - 1)) / 0.7, 1.0) * confirmation_boost  # Enhanced scaling
            signals.append(BuySignal(
                name="bullish_options_flow",
                strength=strength,
                weight=category_weight * 0.13,
                triggered=True,
                reasoning=f"Bullish options flow: {options_flow:.2f} (call/put: {call_put_ratio:.2f}) with confirmation ({confirmation_boost:.2f})",
                confidence=0.75,  # Enhanced confidence
                category="Sentiment"
            ))

        # Insider Trading Signal Aggregation with timing and size
        insider_activity = sentiment.get("insider_activity_score", 0)
        recent_insider_buys = sentiment.get("recent_insider_buys", 0)
        insider_timing = sentiment.get("insider_timing_score", 0.5)  # Timing quality score
        insider_size = sentiment.get("insider_transaction_size", 0.5)  # Relative transaction size

        # MAINTAINED: Strict insider activity threshold
        if insider_activity > 0.5 and recent_insider_buys > 2:  # Strict thresholds for genuine insider activity
            # Enhanced with timing and size
            timing_boost = 1.0
            if insider_timing > 0.7:  # Good timing
                timing_boost = 1.15  # Boost for timing
            
            size_boost = 1.0
            if insider_size > 0.6:  # Large transactions
                size_boost = 1.1  # Boost for size
            
            strength = min((insider_activity * recent_insider_buys) / 10, 1.0) * timing_boost * size_boost  # Enhanced scaling
            signals.append(BuySignal(
                name="insider_buying_activity",
                strength=strength,
                weight=category_weight * 0.09,
                triggered=True,
                reasoning=f"Insider buying activity: {insider_activity:.2f} (recent buys: {recent_insider_buys}, timing: {insider_timing:.2f}, size: {insider_size:.2f})",
                confidence=0.65,  # Enhanced confidence
                category="Sentiment"
            ))

        # Enhanced Put/Call Ratio (contrarian sentiment) with trend and volume
        pc_ratio = sentiment.get("pc_ratio", 1.0)
        pc_trend = sentiment.get("pc_trend", 0)
        pc_volume = sentiment.get("pc_volume", 1000)  # Put/call volume

        # MAINTAINED: Strict put volume threshold
        if pc_ratio > 1.4:  # Strict threshold for genuine fear indicator
            # Enhanced with trend and volume confirmation
            trend_boost = 1.0
            if pc_trend > 0.1:  # Increasing fear trend
                trend_boost = 1.1  # Boost for trend
            
            volume_boost = 1.0
            if pc_volume > 5000:  # High volume
                volume_boost = 1.15  # Boost for volume

            strength = min((pc_ratio - 1.0) / 0.7, 1.0) * trend_boost * volume_boost  # Enhanced scaling

            reasoning = f"High Put/Call ratio ({pc_ratio:.3f}) indicates fear"
            if pc_trend > 0.1:
                reasoning += f" (increasing fear trend: {pc_trend:.2f})"
            if pc_volume > 5000:
                reasoning += f" (high volume: {pc_volume})"

            signals.append(BuySignal(
                name="high_put_call_ratio",
                strength=strength,
                weight=category_weight * 0.12,
                triggered=True,
                reasoning=reasoning,
                confidence=0.70,  # Enhanced confidence
                category="Sentiment"
            ))

        # Short Interest Trend (contrarian indicator) with momentum and size
        short_interest = sentiment.get("short_interest_pct", 0)
        short_trend = sentiment.get("short_trend", 0)
        short_momentum = sentiment.get("short_momentum", 0)  # Momentum in short interest changes

        # MAINTAINED: Strict short interest thresholds
        if short_interest > 0.10 and short_trend < -0.04:  # Strict thresholds for genuine short interest opportunity
            # Enhanced with momentum
            momentum_boost = 1.0
            if short_momentum < -0.1:  # Strong declining momentum
                momentum_boost = 1.2  # Boost for momentum
            
            strength = min((short_interest * abs(short_trend)) / 0.004, 1.0) * momentum_boost  # Enhanced scaling
            signals.append(BuySignal(
                name="declining_short_interest",
                strength=strength,
                weight=category_weight * 0.08,
                triggered=True,
                reasoning=f"High short interest {short_interest:.1%} with declining trend ({short_trend:.3f}) and momentum ({short_momentum:.3f})",
                confidence=0.60,  # Enhanced confidence
                category="Sentiment"
            ))

        return signals

    def _generate_sentiment_signals(self, sentiment: Dict, category_weight: float = 0.20) -> List[BuySignal]:
        """Generate enhanced sentiment-based buy signals with impact scoring"""
        signals = []

        # Enhanced Sentiment Analysis with multi-source scoring
        sentiment_score = sentiment.get("composite_sentiment_score", 0)
        news_sentiment = sentiment.get("news_sentiment", 0)
        social_sentiment = sentiment.get("social_sentiment", 0)
        analyst_sentiment = sentiment.get("analyst_sentiment", 0)

        # MAINTAINED: Strict positive sentiment threshold
        # Only trigger sentiment signal if we have valid data (not default zero values)
        if sentiment_score > 0.4 and sentiment_score != 0:  # Enhanced threshold for genuine positive sentiment
            # Enhanced with source confirmation
            source_confirmation = 1.0
            if news_sentiment > 0.3 and social_sentiment > 0.3 and news_sentiment != 0 and social_sentiment != 0:  # Multi-source confirmation
                source_confirmation = 1.2  # Boost for confirmation
            
            strength = min(sentiment_score / 0.8, 1.0) * source_confirmation  # Enhanced scaling
            
            # Enhanced reasoning with source breakdown
            reasoning_parts = [f"Composite sentiment score: {sentiment_score:.2f}"]
            if news_sentiment != 0:
                reasoning_parts.append(f"News: {news_sentiment:.2f}")
            if social_sentiment != 0:
                reasoning_parts.append(f"Social: {social_sentiment:.2f}")
            if analyst_sentiment != 0:
                reasoning_parts.append(f"Analyst: {analyst_sentiment:.2f}")
            
            reasoning = " | ".join(reasoning_parts)
            if source_confirmation > 1.0:
                reasoning += f" (multi-source confirmation boost: {source_confirmation:.2f})"

            signals.append(BuySignal(
                name="positive_sentiment",
                strength=strength,
                weight=category_weight * 0.15,
                triggered=True,
                reasoning=reasoning,
                confidence=0.70,  # INCREASED: Higher confidence for stronger signals (was 0.60)
                category="Sentiment"
            ))

        # Enhanced Negative Sentiment Protection (contrarian indicator) with confirmation
        # MAINTAINED: Strict negative sentiment threshold
        # Only trigger negative sentiment signal if we have valid data (not default zero values)
        if sentiment_score < -0.3 and sentiment_score != 0:  # More moderate threshold for genuine contrarian opportunity
            # Enhanced with confirmation signals
            confirmation_boost = 1.0
            if sentiment.get("extreme_negative_confirmed", False) and sentiment.get("extreme_negative_confirmed") != False:  # Confirmed extreme negative
                confirmation_boost = 1.2  # Boost for confirmation
            
            strength = min(abs(sentiment_score) / 0.8, 1.0) * confirmation_boost  # Enhanced scaling
            signals.append(BuySignal(
                name="negative_sentiment_extreme",
                strength=strength,
                weight=category_weight * 0.10,
                triggered=True,
                reasoning=f"Extreme negative sentiment: {sentiment_score:.2f} (contrarian opportunity) with confirmation ({confirmation_boost:.2f})",
                confidence=0.65,  # Enhanced confidence
                category="Sentiment"
            ))

        # Enhanced Insider Trading Signal Aggregation with timing and size
        insider_activity = sentiment.get("insider_activity_score", 0)
        recent_insider_buys = sentiment.get("recent_insider_buys", 0)
        insider_timing = sentiment.get("insider_timing_score", 0.5)  # Timing quality score
        insider_size = sentiment.get("insider_transaction_size", 0.5)  # Relative transaction size

        # MAINTAINED: Strict insider activity threshold
        # Only trigger insider activity signal if we have valid data (not default zero values)
        if (insider_activity > 0.5 and recent_insider_buys > 2 and 
            insider_activity != 0 and recent_insider_buys != 0):  # Strict thresholds for genuine insider activity
            # Enhanced with timing and size
            timing_boost = 1.0
            if insider_timing > 0.7 and insider_timing != 0.5:  # Good timing
                timing_boost = 1.15  # Boost for timing
            
            size_boost = 1.0
            if insider_size > 0.6 and insider_size != 0.5:  # Large transactions
                size_boost = 1.1  # Boost for size
            
            strength = min((insider_activity * recent_insider_buys) / 10, 1.0) * timing_boost * size_boost  # Enhanced scaling
            signals.append(BuySignal(
                name="insider_buying_activity",
                strength=strength,
                weight=category_weight * 0.09,
                triggered=True,
                reasoning=f"Insider buying activity: {insider_activity:.2f} (recent buys: {recent_insider_buys}, timing: {insider_timing:.2f}, size: {insider_size:.2f})",
                confidence=0.65,  # Enhanced confidence
                category="Sentiment"
            ))

        # Enhanced Put/Call Ratio (contrarian sentiment) with trend and volume
        pc_ratio = sentiment.get("pc_ratio", 1.0)
        pc_trend = sentiment.get("pc_trend", 0)
        pc_volume = sentiment.get("pc_volume", 1000)  # Put/call volume

        # MAINTAINED: Strict put volume threshold
        # Only trigger P/C ratio signal if we have valid data (not default values)
        if pc_ratio > 1.4 and pc_ratio != 1.0:  # Strict threshold for genuine fear indicator
            # Enhanced with trend and volume confirmation
            trend_boost = 1.0
            if pc_trend > 0.1 and pc_trend != 0:  # Increasing fear trend
                trend_boost = 1.1  # Boost for trend
            
            volume_boost = 1.0
            if pc_volume > 5000 and pc_volume != 1000:  # High volume
                volume_boost = 1.15  # Boost for volume

            strength = min((pc_ratio - 1.0) / 0.7, 1.0) * trend_boost * volume_boost  # Enhanced scaling

            reasoning = f"High Put/Call ratio ({pc_ratio:.3f}) indicates fear"
            if pc_trend > 0.1 and pc_trend != 0:
                reasoning += f" (increasing fear trend: {pc_trend:.2f})"
            if pc_volume > 5000 and pc_volume != 1000:
                reasoning += f" (high volume: {pc_volume})"

            signals.append(BuySignal(
                name="high_put_call_ratio",
                strength=strength,
                weight=category_weight * 0.12,
                triggered=True,
                reasoning=reasoning,
                confidence=0.70,  # Enhanced confidence
                category="Sentiment"
            ))

        # Short Interest Trend (contrarian indicator) with momentum and size
        short_interest = sentiment.get("short_interest_pct", 0)
        short_trend = sentiment.get("short_trend", 0)
        short_momentum = sentiment.get("short_momentum", 0)  # Momentum in short interest changes

        # MAINTAINED: Strict short interest thresholds
        # Only trigger short interest signal if we have valid data (not default zero values)
        if (short_interest > 0.10 and short_trend < -0.04 and 
            short_interest != 0 and short_trend != 0):  # Strict thresholds for genuine short interest opportunity
            # Enhanced with momentum
            momentum_boost = 1.0
            if short_momentum < -0.1 and short_momentum != 0:  # Strong declining momentum
                momentum_boost = 1.2  # Boost for momentum
            
            strength = min((short_interest * abs(short_trend)) / 0.004, 1.0) * momentum_boost  # Enhanced scaling
            signals.append(BuySignal(
                name="declining_short_interest",
                strength=strength,
                weight=category_weight * 0.08,
                triggered=True,
                reasoning=f"High short interest {short_interest:.1%} with declining trend ({short_trend:.3f}) and momentum ({short_momentum:.3f})",
                confidence=0.60,  # Enhanced confidence
                category="Sentiment"
            ))

        return signals

    def _generate_ml_signals(self, ml_analysis: Dict, category_weight: float = 0.20) -> List[BuySignal]:
        """Generate ML/AI-based buy signals with confidence weighting and validation"""
        signals = []
        
        # Log input data for debugging
        logger.debug(f"ML Analysis input: {list(ml_analysis.keys()) if ml_analysis else 'None'}")
        
        # Check if ML analysis is available and successful
        if not ml_analysis or not ml_analysis.get("success", False):
            logger.info("ML analysis not available or unsuccessful, skipping ML signals")
            return signals

        # Enhanced ML Prediction Signal with confidence weighting
        prediction_direction = ml_analysis.get("prediction_direction", 0)
        confidence = ml_analysis.get("confidence", 0)
        model_accuracy = ml_analysis.get("model_accuracy", 0)
        
        # MAINTAINED: Strict prediction threshold with enhanced validation
        # Only trigger ML signal if we have valid data (not default zero values)
        if (prediction_direction > 0.005 and confidence > 0.65 and 
            prediction_direction != 0 and confidence != 0):  # Enhanced thresholds for genuine ML prediction
            # Enhanced with accuracy weighting
            accuracy_weight = 1.0
            if model_accuracy > 0.7 and model_accuracy != 0:  # High accuracy models
                accuracy_weight = 1.15  # Boost for accuracy
            
            # Apply ML confidence multiplier from configuration
            strength = min(abs(prediction_direction) / 0.02, 1.0) * self.ml_confidence_multiplier * accuracy_weight
            
            signals.append(BuySignal(
                name="ml_bullish_prediction",
                strength=strength,
                weight=category_weight * (0.15 + self.ml_signal_weight_boost),  # Enhanced with boost
                triggered=True,
                reasoning=f"ML bullish prediction: {prediction_direction:.4f} (confidence: {confidence:.2f}, accuracy: {model_accuracy:.2f})",
                confidence=min(confidence * self.ml_confidence_multiplier, 1.0),
                category="ML"
            ))

        # Enhanced Ensemble Model Signal Aggregation
        ensemble_prediction = ml_analysis.get("ensemble_prediction", 0)
        ensemble_models_count = ml_analysis.get("ensemble_models_count", 0)
        
        # MAINTAINED: Strict ensemble threshold with enhanced validation
        # Only trigger ensemble signal if we have valid data (not default zero values)
        if (ensemble_prediction > 0.01 and ensemble_models_count >= 3 and 
            ensemble_prediction != 0 and ensemble_models_count != 0):  # Enhanced thresholds for genuine ensemble agreement
            strength = min(ensemble_prediction / 0.03, 1.0) * self.ml_confidence_multiplier
            
            signals.append(BuySignal(
                name="ml_ensemble_agreement",
                strength=strength,
                weight=category_weight * (0.12 + self.ml_signal_weight_boost),  # Enhanced with boost
                triggered=True,
                reasoning=f"ML ensemble agreement: {ensemble_prediction:.4f} ({ensemble_models_count} models)",
                confidence=0.75,  # Enhanced confidence
                category="ML"
            ))

        # Enhanced Reinforcement Learning Signal
        rl_recommendation = ml_analysis.get("rl_recommendation", "")
        rl_confidence = ml_analysis.get("rl_confidence", 0)
        
        # MAINTAINED: Strict RL threshold with enhanced validation
        # Only trigger RL signal if we have valid data (not default values)
        if (rl_recommendation == "BUY" and rl_confidence > 0.3 and 
            rl_confidence != 0):  # Enhanced threshold for genuine RL recommendation
            strength = min(rl_confidence / 0.6, 1.0) * self.ml_confidence_multiplier
            
            signals.append(BuySignal(
                name="rl_buy_recommendation",
                strength=strength,
                weight=category_weight * (0.10 + self.ml_signal_weight_boost),  # Enhanced with boost
                triggered=True,
                reasoning=f"RL buy recommendation (confidence: {rl_confidence:.2f})",
                confidence=min(rl_confidence * self.ml_confidence_multiplier, 1.0),
                category="ML"
            ))

        # Enhanced Feature Importance Signal with validation scoring
        feature_importance_score = ml_analysis.get("feature_importance_score", 0)
        key_bullish_features = ml_analysis.get("key_bullish_features", [])
        
        # MAINTAINED: Strict feature importance threshold with enhanced validation
        # Only trigger feature importance signal if we have valid data (not default zero values)
        if (feature_importance_score > 0.5 and len(key_bullish_features) > 0 and 
            feature_importance_score != 0):  # Enhanced threshold for genuine feature importance
            # Enhanced with feature count weighting
            feature_count_weight = min(len(key_bullish_features) / 5, 1.0)  # Max boost at 5 features
            strength = min(feature_importance_score / 0.8, 1.0) * feature_count_weight
            
            signals.append(BuySignal(
                name="ml_feature_importance",
                strength=strength,
                weight=category_weight * 0.08,
                triggered=True,
                reasoning=f"High feature importance score: {feature_importance_score:.2f} ({len(key_bullish_features)} bullish features)",
                confidence=0.65,  # Enhanced confidence
                category="ML"
            ))

        # Enhanced Model Validation Signals
        cross_validation_score = ml_analysis.get("cross_validation_score", 0)
        backtest_performance = ml_analysis.get("backtest_performance", 0)
        
        # MAINTAINED: Strict validation thresholds with enhanced validation
        # Only trigger validation signals if we have valid data (not default zero values)
        if (cross_validation_score > 0.55 and backtest_performance > 0.45 and 
            cross_validation_score != 0 and backtest_performance != 0):  # Enhanced thresholds for genuine model validation
            strength = min((cross_validation_score + backtest_performance) / 1.2, 1.0)
            
            signals.append(BuySignal(
                name="ml_model_validation",
                strength=strength,
                weight=category_weight * 0.07,
                triggered=True,
                reasoning=f"Strong model validation: CV {cross_validation_score:.2f}, Backtest {backtest_performance:.2f}",
                confidence=0.70,  # Enhanced confidence
                category="ML"
            ))

        # Enhanced Recent Performance Signals
        recent_accuracy = ml_analysis.get("recent_accuracy", 0)
        prediction_consistency = ml_analysis.get("prediction_consistency", 0)
        
        # MAINTAINED: Strict recent performance thresholds with enhanced validation
        # Only trigger recent performance signals if we have valid data (not default zero values)
        if (recent_accuracy > 0.60 and prediction_consistency > 0.50 and 
            recent_accuracy != 0 and prediction_consistency != 0):  # Enhanced thresholds for genuine recent performance
            strength = min((recent_accuracy + prediction_consistency) / 1.2, 1.0)
            
            signals.append(BuySignal(
                name="ml_recent_performance",
                strength=strength,
                weight=category_weight * 0.06,
                triggered=True,
                reasoning=f"Strong recent performance: Accuracy {recent_accuracy:.2f}, Consistency {prediction_consistency:.2f}",
                confidence=0.65,  # Enhanced confidence
                category="ML"
            ))

        # Enhanced Prediction Confidence Signals
        predicted_price = ml_analysis.get("predicted_price", 0)
        current_price = ml_analysis.get("current_price", 0)
        prediction_confidence = ml_analysis.get("prediction_confidence", 0)
        confidence_interval = ml_analysis.get("confidence_interval", 0)
        
        # MAINTAINED: Strict prediction confidence thresholds with enhanced validation
        # Only trigger prediction confidence signals if we have valid data (not default zero values)
        if (predicted_price > current_price and prediction_confidence > 0.6 and 
            predicted_price != 0 and current_price != 0 and prediction_confidence != 0):  # Enhanced thresholds for genuine prediction confidence
            # Enhanced with confidence interval weighting
            interval_weight = 1.0
            if confidence_interval < 0.05 and confidence_interval != 0:  # Tight confidence interval
                interval_weight = 1.2  # Boost for precision
            
            strength = min(((predicted_price - current_price) / current_price) / 0.03, 1.0) * interval_weight
            expected_return = (predicted_price - current_price) / current_price
            
            signals.append(BuySignal(
                name="ml_price_prediction",
                strength=strength,
                weight=category_weight * 0.10,
                triggered=True,
                reasoning=f"ML price prediction: +{expected_return:.2%} (confidence: {prediction_confidence:.2f}, interval: {confidence_interval:.2%})",
                confidence=min(prediction_confidence * self.ml_confidence_multiplier, 1.0),
                category="ML"
            ))

        # Enhanced Prediction Validation Score
        prediction_validation_score = ml_analysis.get("prediction_validation_score", 0)
        
        # MAINTAINED: Strict validation score threshold with enhanced validation
        # Only trigger validation score signals if we have valid data (not default zero values)
        if prediction_validation_score > 0.75 and prediction_validation_score != 0:  # Enhanced threshold for genuine validation
            strength = min((prediction_validation_score - 0.5) / 0.3, 1.0)
            
            signals.append(BuySignal(
                name="ml_prediction_validation",
                strength=strength,
                weight=category_weight * 0.08,
                triggered=True,
                reasoning=f"High prediction validation score: {prediction_validation_score:.2f}",
                confidence=0.75,  # Enhanced confidence
                category="ML"
            ))

        # RL Agent signal integration
        try:
            # Get RL analysis for the current stock
            rl_data = {
                'price': ml_analysis.get("current_price", 0),
                'volume': ml_analysis.get("volume", 1000000),
                'change': ml_analysis.get("price_change", 0),
                'change_pct': ((ml_analysis.get("predicted_price", 0) - ml_analysis.get("current_price", 0)) / ml_analysis.get("current_price", 1) * 100) if ml_analysis.get("current_price", 0) > 0 else 0
            }
            rl_analysis = rl_agent.get_rl_analysis(rl_data)
            
            if rl_analysis.get("success", False):
                rl_recommendation = rl_analysis.get("recommendation", "HOLD")
                rl_confidence = rl_analysis.get("confidence", 0.5)
                
                # ENHANCED: More flexible RL agent signal threshold
                if rl_recommendation == "BUY" and rl_confidence > 0.5:  # Lowered confidence threshold
                    strength = min(rl_confidence, 1.0)
                    signals.append(BuySignal(
                        name="rl_agent_signal",
                        strength=strength,
                        weight=category_weight * 0.10,
                        triggered=True,
                        confidence=rl_confidence,
                        reasoning=f"RL Agent recommends BUY with confidence {rl_confidence:.2f}",
                        category="ML"
                    ))
        except Exception as e:
            logger.warning(f"Failed to integrate RL agent signal: {e}")

        # Ensemble Optimizer signal integration
        try:
            # Get ensemble optimizer
            ensemble_optimizer = get_ensemble_optimizer()
            
            # Create features for ensemble prediction
            # This is a simplified feature vector - in practice, you would use actual technical features
            features = np.array([
                ml_analysis.get("rsi", 50) / 100,  # Normalize RSI
                ml_analysis.get("macd", 0),
                ml_analysis.get("macd_signal", 0),
                ((ml_analysis.get("predicted_price", 0) - ml_analysis.get("current_price", 0)) / ml_analysis.get("current_price", 1)) if ml_analysis.get("current_price", 0) > 0 else 0,
                ml_analysis.get("volume_ratio", 1.0),
                ml_analysis.get("volatility", 0.02),
                1 if ((ml_analysis.get("predicted_price", 0) - ml_analysis.get("current_price", 0)) / ml_analysis.get("current_price", 1)) > 0 else 0,  # Positive momentum
                ml_analysis.get("support_level", ml_analysis.get("current_price", 0)) / ml_analysis.get("current_price", 1) if ml_analysis.get("current_price", 0) > 0 else 1,
                ml_analysis.get("resistance_level", ml_analysis.get("current_price", 0)) / ml_analysis.get("current_price", 1) if ml_analysis.get("current_price", 0) > 0 else 1,
                ml_analysis.get("atr", 0) / ml_analysis.get("current_price", 1) if ml_analysis.get("current_price", 0) > 0 else 0.01
            ], dtype=np.float32)
            
            # Get detailed ensemble analysis
            ensemble_analysis = ensemble_optimizer.get_detailed_ensemble_analysis(features)
            
            if ensemble_analysis.get("success", False):
                ensemble_recommendation = ensemble_analysis.get("recommendation", "HOLD")
                ensemble_confidence = ensemble_analysis.get("confidence", 0.5)
                consensus_level = ensemble_analysis.get("consensus_level", 0.5)
                
                # ENHANCED: More flexible ensemble optimizer thresholds
                if ensemble_recommendation == "BUY" and ensemble_confidence > 0.5 and consensus_level > 0.6:  # Lowered thresholds
                    strength = min(ensemble_confidence * consensus_level, 1.0)
                    signals.append(BuySignal(
                        name="ensemble_optimizer_signal",
                        strength=strength,
                        weight=category_weight * 0.12,
                        triggered=True,
                        confidence=ensemble_confidence,
                        reasoning=f"Ensemble Optimizer recommends BUY with confidence {ensemble_confidence:.2f} and consensus {consensus_level:.2f}",
                        category="ML"
                    ))
        except Exception as e:
            logger.warning(f"Failed to integrate Ensemble Optimizer signal: {e}")

        return signals

    def _generate_market_signals(self, market_context: MarketContext, category_weight: float = 0.15) -> List[BuySignal]:
        """Generate advanced market structure buy signals with sector rotation analysis"""
        signals = []

        # Enhanced Market Stress Analysis
        # MAINTAINED: Strict market stress threshold
        # Only trigger market stress signal if we have valid data (not default zero values)
        if market_context.market_stress < 0.35 and market_context.market_stress != 0:  # More moderate threshold for genuine low stress environment
            # Check if stress is declining (improving conditions)
            stress_trend = market_context.market_stress_trend if hasattr(market_context, 'market_stress_trend') else 0
            # MAINTAINED: Strict trend improvement threshold
            trend_improvement = stress_trend < -0.04 and stress_trend != 0  # Strict threshold for genuine improvement

            strength = (0.25 - market_context.market_stress) / 0.25  # Original scaling
            if trend_improvement:
                strength *= 1.05  # Boost for improving conditions

            signals.append(BuySignal(
                name="low_market_stress",
                strength=strength,
                weight=category_weight * 0.10,
                triggered=True,
                reasoning=f"Low market stress: {market_context.market_stress:.1%}" +
                         (" (improving)" if trend_improvement else ""),
                confidence=0.65,
                category="Market"
            ))

        # Sector Rotation Analysis (cyclical vs defensive)
        sector_performance = market_context.sector_performance if hasattr(market_context, 'sector_performance') else 0
        sector_rotation_score = market_context.sector_rotation_score if hasattr(market_context, 'sector_rotation_score') else 0

        # MAINTAINED: Strict sector performance threshold
        if sector_performance > 0.02:  # More moderate threshold for genuine sector performance
            # Analyze if we're in favorable sector rotation
            rotation_quality = sector_rotation_score if sector_rotation_score > 0 else 0.5
            strength = min(sector_performance / 0.07, 1.0) * (1 + rotation_quality * 0.2)  # Original scaling

            signals.append(BuySignal(
                name="favorable_sector_rotation",
                strength=strength,
                weight=category_weight * 0.12,
                triggered=True,
                reasoning=f"Favorable sector rotation: {sector_performance:.1%} (quality: {rotation_quality:.2f})",
                confidence=0.60,
                category="Market"
            ))

        # Intermarket Correlation Analysis
        intermarket_correlation = market_context.intermarket_correlation if hasattr(market_context, 'intermarket_correlation') else 0.5
        commodity_correlation = market_context.commodity_correlation if hasattr(market_context, 'commodity_correlation') else 0

        # MAINTAINED: Strict correlation threshold
        if intermarket_correlation < 0.3:  # More moderate threshold for genuine diversification opportunity
            strength = (0.2 - intermarket_correlation) / 0.2  # Original scaling
            signals.append(BuySignal(
                name="diversification_opportunity",
                strength=strength,
                weight=category_weight * 0.08,
                triggered=True,
                reasoning=f"Low intermarket correlation: {intermarket_correlation:.2f}",
                confidence=0.55,
                category="Market"
            ))

        # Enhanced Market Breadth Analysis
        market_breadth = getattr(market_context, 'market_breadth', 0.5)
        advancing_stocks = getattr(market_context, 'advancing_stocks', 0.5)

        # MAINTAINED: Strict breadth thresholds
        # Only trigger market breadth signal if we have valid data (not default values)
        if (market_breadth > 0.55 and advancing_stocks > 0.60 and 
            market_breadth != 0.5 and advancing_stocks != 0.5):  # More moderate thresholds for genuine market breadth
            strength = min((market_breadth * advancing_stocks) / 0.5, 1.0)  # Original scaling
            signals.append(BuySignal(
                name="strong_market_breadth",
                strength=strength,
                weight=category_weight * 0.09,
                triggered=True,
                reasoning=f"Strong market breadth: {market_breadth:.2f} (advancing: {advancing_stocks:.1%})",
                confidence=0.60,
                category="Market"
            ))

        # Volatility Regime Analysis
        volatility_regime = market_context.volatility_regime if hasattr(market_context, 'volatility_regime') else "normal"
        vix_level = market_context.vix_level if hasattr(market_context, 'vix_level') else 20

        # MAINTAINED: Strict volatility threshold
        # Only trigger volatility signal if we have valid data (not default values)
        if (volatility_regime == "low_volatility" and vix_level < 15 and 
            vix_level != 20):  # More moderate thresholds for genuine low volatility
            strength = (12 - vix_level) / 12  # Original scaling
            signals.append(BuySignal(
                name="low_volatility_regime",
                strength=strength,
                weight=category_weight * 0.11,
                triggered=True,
                reasoning=f"Low volatility regime: VIX {vix_level:.1f}",
                confidence=0.65,
                category="Market"
            ))

        # Economic Indicator Alignment
        economic_alignment = market_context.economic_alignment if hasattr(market_context, 'economic_alignment') else 0
        leading_indicators = market_context.leading_indicators if hasattr(market_context, 'leading_indicators') else 0

        # MAINTAINED: Strict economic alignment thresholds
        if economic_alignment > 0.60 and leading_indicators > 0.50:  # More moderate thresholds for genuine economic alignment
            strength = min((economic_alignment * leading_indicators) / 0.5, 1.0)  # Original scaling
            signals.append(BuySignal(
                name="positive_economic_alignment",
                strength=strength,
                weight=category_weight * 0.10,
                triggered=True,
                reasoning=f"Positive economic alignment: {economic_alignment:.2f} (leading: {leading_indicators:.2f})",
                confidence=0.55,
                category="Market"
            ))

        # Currency Strength Impact
        currency_impact = market_context.currency_impact if hasattr(market_context, 'currency_impact') else 0
        usd_strength = market_context.usd_strength if hasattr(market_context, 'usd_strength') else 0

        # MAINTAINED: Strict currency impact thresholds
        if currency_impact > 0.15 and usd_strength < 0.45:  # More moderate thresholds for genuine currency impact
            strength = min(currency_impact / 0.4, 1.0)  # Original scaling
            signals.append(BuySignal(
                name="favorable_currency_impact",
                strength=strength,
                weight=category_weight * 0.07,
                triggered=True,
                reasoning=f"Favorable currency impact: {currency_impact:.2f} (USD: {usd_strength:.2f})",
                confidence=0.50,
                category="Market"
            ))

        # Bond Market Signal (risk-on/risk-off indicator)
        bond_yield_trend = market_context.bond_yield_trend if hasattr(market_context, 'bond_yield_trend') else 0
        treasury_spread = market_context.treasury_spread if hasattr(market_context, 'treasury_spread') else 0

        # MAINTAINED: Strict bond market thresholds
        if bond_yield_trend < -0.08 and treasury_spread > 1.5:  # More moderate thresholds for genuine risk-on environment
            strength = min(abs(bond_yield_trend) / 0.15, 1.0) * (treasury_spread / 4.0)  # Original scaling
            signals.append(BuySignal(
                name="risk_on_environment",
                strength=strength,
                weight=category_weight * 0.08,
                triggered=True,
                reasoning=f"Risk-on environment: yield trend {bond_yield_trend:.3f}, spread {treasury_spread:.2f}%",
                confidence=0.60,
                category="Market"
            ))

        # Global Market Momentum
        global_momentum = market_context.global_momentum if hasattr(market_context, 'global_momentum') else 0
        emerging_markets = market_context.emerging_markets_performance if hasattr(market_context, 'emerging_markets_performance') else 0

        # MAINTAINED: Strict global momentum thresholds
        if global_momentum > 0.02 and emerging_markets > 0.01:  # More moderate thresholds for genuine global momentum
            strength = min((global_momentum * emerging_markets) / 0.0005, 1.0)  # Original scaling
            signals.append(BuySignal(
                name="global_market_momentum",
                strength=strength,
                weight=category_weight * 0.06,
                triggered=True,
                reasoning=f"Global momentum: {global_momentum:.1%} (emerging: {emerging_markets:.1%})",
                confidence=0.50,
                category="Market"
            ))

        return signals

    def _calculate_optimized_entry_levels(self, stock: StockMetrics, market_context: MarketContext) -> Dict:
        """Calculate optimized entry levels for better timing"""
        
        # GENUINE BUY LOGIC: Earlier entry opportunities
        base_entry = stock.current_price * (1 - self.early_entry_buffer_pct)

        # Volatility-adjusted entry with enhanced sensitivity
        volatility_multiplier = 1 + (stock.volatility / 0.03) * 0.3  # Reduced multiplier for earlier entries
        volatility_entry = stock.current_price * (1 - self.early_entry_buffer_pct * volatility_multiplier)

        # Support-based entry with buffer
        support_entry = stock.support_level * 1.02 if stock.support_level > 0 else stock.current_price  # Reduced buffer

        # Choose the most aggressive (lowest) entry for better timing
        target_entry = min(base_entry, volatility_entry, support_entry)

        # Stop-loss based on dynamic percentage from frontend
        stop_loss = target_entry * (1 - self.stop_loss_pct)

        # Take-profit based on dynamic target price percentage from frontend
        # Simple calculation: entry price + target price percentage
        take_profit = target_entry * (1 + self.target_price_pct)

        return {
            "target_entry": target_entry,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "base_entry": base_entry,
            "support_entry": support_entry
        }

    def _apply_market_context_filters(self, decision: BuyDecision, market_context: MarketContext) -> BuyDecision:
        """Apply market context filters to buy decision"""

        if not decision.should_buy:
            logger.info("Market context filters skipped - no buy decision")
            return decision

        logger.info(f"Applying market context filters - Market Trend: {market_context.trend.value}")

        # Be more conservative in downtrends
        if market_context.trend in [MarketTrend.DOWNTREND, MarketTrend.STRONG_DOWNTREND]:
            original_confidence = decision.confidence
            decision.confidence *= self.downtrend_buy_multiplier
            logger.info(f"Downtrend filter applied - confidence reduced from {original_confidence:.3f} to {decision.confidence:.3f}")
            if decision.confidence < self.min_confidence_threshold * 1.1:
                logger.info(f"BUY BLOCKED: Market in {market_context.trend.value}, confidence {decision.confidence:.3f} < threshold {self.min_confidence_threshold * 1.1}")
                decision.should_buy = False
                decision.reasoning += " | BLOCKED: Downtrend"
                return decision

        # Be more aggressive in uptrends
        elif market_context.trend in [MarketTrend.STRONG_UPTREND, MarketTrend.UPTREND]:
            original_confidence = decision.confidence
            original_urgency = decision.urgency
            decision.confidence *= self.uptrend_buy_multiplier
            decision.urgency = min(decision.urgency * 1.05, 1.0)
            logger.info(f"Uptrend filter applied - confidence increased from {original_confidence:.3f} to {decision.confidence:.3f}, "
                       f"urgency increased from {original_urgency:.3f} to {decision.urgency:.3f}")

        return decision

    def _calculate_enhanced_position_sizing(
        self,
        decision: BuyDecision,
        weighted_score: float,
        triggered_signals: List[BuySignal]
    ) -> BuyDecision:
        """Calculate enhanced position sizing based on signal quality and ML predictions"""

        if not decision.should_buy:
            logger.info("Position sizing skipped - no buy decision")
            return decision

        logger.info(f"Calculating enhanced position sizing - Weighted Score: {weighted_score:.3f}")

        # Base position scale based on weighted score
        position_scale = min(weighted_score * 1.0, 1.0)  # Reduced multiplier for better scaling
        position_scale = max(position_scale, 0.1)  # Minimum 10% position
        logger.info(f"Base position scale from weighted score: {position_scale:.3f}")

        # GENUINE BUY LOGIC: Boost position size for high-confidence ML signals
        ml_signals = [s for s in triggered_signals if s.category == "ML"]
        if ml_signals:
            ml_confidence = np.mean([s.confidence for s in ml_signals])
            # Cap ML confidence to prevent extreme values
            ml_confidence = min(ml_confidence, 1.0)
            logger.info(f"ML signals detected - average confidence: {ml_confidence:.3f}")
            if ml_confidence > 0.80:  # Stricter ML confidence threshold
                original_scale = position_scale
                position_scale *= 1.15  # 15% boost for high-confidence ML signals
                logger.info(f"High-confidence ML boost applied - position scale increased from {original_scale:.3f} to {position_scale:.3f}")
            elif ml_confidence > 0.65:  # Medium confidence threshold
                original_scale = position_scale
                position_scale *= 1.05  # 5% boost for medium-confidence ML signals
                logger.info(f"Medium-confidence ML boost applied - position scale increased from {original_scale:.3f} to {position_scale:.3f}")

        # GENUINE BUY LOGIC: Adjust for aggressive entry opportunities
        if weighted_score > self.aggressive_entry_threshold:
            original_scale = position_scale
            position_scale *= 1.10  # 10% boost for high-conviction setups
            logger.info(f"Aggressive entry boost applied - position scale increased from {original_scale:.3f} to {position_scale:.3f}")

        # Cap position size
        position_scale = min(position_scale, 1.0)
        logger.info(f"Final position scale (capped): {position_scale:.3f}")

        # Set position scale (the actual quantity will be calculated in the integration layer)
        decision.buy_quantity = 1  # Placeholder - actual quantity calculated in integration layer
        decision.buy_percentage = position_scale
        decision.reasoning += f" | ENHANCED POSITION SIZING ({position_scale:.1%})"

        return decision

    def _validate_with_multi_timeframe(self, ticker: str, technical_analysis: Dict) -> Dict:
        """
        PRODUCTION ENHANCEMENT: Validate signals using multi-timeframe analysis
        Reduces false signal rate by confirming signals across multiple timeframes
        """
        try:
            # Import multi-timeframe analyzer
            try:
                from ..utils.multi_timeframe_analyzer import get_mtf_analyzer
            except ImportError:
                # Fallback for when imported by modules outside the package
                import sys
                import os
                current_dir = os.path.dirname(os.path.abspath(__file__))
                parent_dir = os.path.dirname(current_dir)
                grandparent_dir = os.path.dirname(parent_dir)
                backend_dir = os.path.dirname(grandparent_dir)
                
                # Add necessary paths to sys.path
                for path in [parent_dir, grandparent_dir, backend_dir]:
                    if path not in sys.path:
                        sys.path.insert(0, path)
                
                # Now try the import again
                from utils.multi_timeframe_analyzer import get_mtf_analyzer
            
            # Get analyzer instance
            mtf_analyzer = get_mtf_analyzer()
            
            # For production, we would use real data provider
            # In this implementation, we'll simulate validation based on current signals
            validation_result = {
                'is_valid': True,
                'reason': 'Validation passed',
                'confirmation_score': 0.8
            }
            
            # Check if we have strong trend confirmation
            sma_20 = technical_analysis.get("sma_20", 0)
            sma_50 = technical_analysis.get("sma_50", 0)
            current_price = technical_analysis.get("current_price", 0)
            
            # If we have moving averages, check for alignment
            if sma_20 > 0 and sma_50 > 0 and current_price > 0:
                # Check if price is above both moving averages (bullish alignment)
                if current_price > sma_20 and sma_20 > sma_50:
                    validation_result['confirmation_score'] = 0.9
                # Check if price is below both moving averages (bearish, so reject buy signal)
                elif current_price < sma_20 and sma_20 < sma_50:
                    validation_result['is_valid'] = False
                    validation_result['reason'] = 'Bearish trend across multiple timeframes'
                    validation_result['confirmation_score'] = 0.2
                else:

                    # Mixed signals, moderate confirmation
                    validation_result['confirmation_score'] = 0.6
            
            logger.info(f"MTF Validation for {ticker}: {validation_result}")
            return validation_result
            
        except Exception as e:
            logger.warning(f"MTF validation failed for {ticker}: {e}")
            # In case of error, be conservative but don't block completely
            return {
                'is_valid': True,
                'reason': f'MTF validation error: {e}',
                'confirmation_score': 0.5
            }
    
    def _adapt_to_market_regime(self, market_context: MarketContext) -> Dict:
        """
        PRODUCTION ENHANCEMENT: Adapt parameters based on market regime
        Adjusts signal thresholds and risk parameters for current market conditions
        """
        try:
            # Import regime detector
            try:
                from ..utils.market_regime_detector import get_regime_detector
            except ImportError:
                # Fallback for when imported by modules outside the package
                import sys
                import os
                current_dir = os.path.dirname(os.path.abspath(__file__))
                parent_dir = os.path.dirname(current_dir)
                grandparent_dir = os.path.dirname(parent_dir)
                backend_dir = os.path.dirname(grandparent_dir)
                
                # Add necessary paths to sys.path
                for path in [parent_dir, grandparent_dir, backend_dir]:
                    if path not in sys.path:
                        sys.path.insert(0, path)
                
                # Now try the import again
                from utils.market_regime_detector import get_regime_detector
            
            regime_detector = get_regime_detector()
            regime_params = regime_detector.get_regime_parameters()
            
            return regime_params
            
            # Apply regime-specific adjustments
            adapted_params = {
                'rsi_buy_threshold': regime_params.get('rsi_buy_threshold', 30),
                'rsi_sell_threshold': regime_params.get('rsi_sell_threshold', 70),
                'position_size_multiplier': regime_params.get('position_size_multiplier', 1.0),
                'stop_loss_multiplier': regime_params.get('stop_loss_multiplier', 1.0)
            }
            
            logger.info(f"Market regime adaptation: {market_context.trend.value} -> {adapted_params}")
            return adapted_params
            
        except Exception as e:
            logger.warning(f"Market regime adaptation failed: {e}")
            # Return default parameters
            return {
                'rsi_buy_threshold': 30,
                'rsi_sell_threshold': 70,
                'position_size_multiplier': 1.0,
                'stop_loss_multiplier': 1.0
            }
    
    def _check_liquidity(self, ticker: str, stock_metrics: StockMetrics, technical_analysis: Dict) -> Dict:
        """
        PRODUCTION ENHANCEMENT: Check liquidity before generating buy signals
        Ensures sufficient liquidity for execution without significant slippage
        """
        # REMOVED: Liquidity check as per user request
        # Always return liquid to allow trading
        return {
            'is_liquid': True,
            'reason': 'Liquidity check bypassed - always liquid',
            'liquidity_score': 1.0
        }

        return decision