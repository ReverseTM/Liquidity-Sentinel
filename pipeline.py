"""
Main pipeline: data collection → LSI computation → backtest.

Usage:
  python pipeline.py           # запуск с реальными данными (кэш + HTTP, синтетика как fallback)
  python pipeline.py --demo    # офлайн-режим: только синтетические данные, без HTTP запросов
  python pipeline.py --update  # инкрементальное обновление (из кэша или свежий HTTP)
  python pipeline.py --backtest # только бэктест на уже сохранённых данных
  python pipeline.py --schedule # демон ежедневного обновления
"""
import argparse
import logging
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("pipeline")


def run_init(demo: bool = False):
    mode = "DEMO (синтетические данные)" if demo else "реальные данные (HTTP + fallback)"
    logger.info("=== RU Liquidity Sentinel — Init [%s] ===", mode)
    t0 = time.time()

    from aggregation.lsi import run_pipeline
    from aggregation.backtest import run_backtest

    lsi_df = run_pipeline(force_synthetic=demo, retrain=True)

    logger.info("Running backtest...")
    results = run_backtest(lsi_df)

    if results.get("episode_stats"):
        logger.info("Backtest episode stats:")
        for ep in results["episode_stats"]:
            logger.info("  %s: LSI avg=%.1f, max=%.1f, >40: %.0f%%, >70: %.0f%%",
                        ep["episode"], ep["LSI_mean"], ep["LSI_max"],
                        ep["pct_above_40"], ep["pct_above_70"])

    if results.get("threshold_metrics"):
        for m in results["threshold_metrics"]:
            logger.info("  Threshold %d: P=%.3f R=%.3f F1=%.3f",
                        m["threshold"], m["precision"], m["recall"], m["f1"])

    elapsed = time.time() - t0
    logger.info("Pipeline complete in %.1fs. Latest LSI: %.1f (%s)",
                elapsed,
                lsi_df["LSI"].iloc[-1] if not lsi_df.empty else 0,
                lsi_df["status"].iloc[-1] if not lsi_df.empty else "N/A")


def run_update():
    logger.info("=== Incremental update (реальные данные) ===")
    from aggregation.lsi import run_pipeline
    lsi_df = run_pipeline(force_synthetic=False, retrain=False)
    logger.info("Update complete. Latest LSI: %.1f (%s)",
                lsi_df["LSI"].iloc[-1] if not lsi_df.empty else 0,
                lsi_df["status"].iloc[-1] if not lsi_df.empty else "N/A")


def run_backtest_only():
    logger.info("=== Backtest only ===")
    from aggregation.lsi import load_lsi
    from aggregation.backtest import run_backtest
    lsi_df = load_lsi()
    if lsi_df.empty:
        logger.error("No LSI data found. Run pipeline first.")
        sys.exit(1)
    run_backtest(lsi_df)
    logger.info("Backtest complete.")


def schedule_updates():
    import schedule
    logger.info("Starting scheduled update service (daily at 18:30 MSK)")
    schedule.every().day.at("15:30").do(run_update)
    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RU Liquidity Sentinel Pipeline")
    parser.add_argument("--demo",     action="store_true", help="Офлайн-режим: только синтетика, без HTTP")
    parser.add_argument("--update",   action="store_true", help="Инкрементальное обновление")
    parser.add_argument("--backtest", action="store_true", help="Только бэктест")
    parser.add_argument("--schedule", action="store_true", help="Демон ежедневного обновления")
    args = parser.parse_args()

    if args.backtest:
        run_backtest_only()
    elif args.update:
        run_update()
    elif args.schedule:
        schedule_updates()
    else:
        run_init(demo=args.demo)
