import os
import toml
import typer
import logging
import pickle
import warnings
from tqdm import tqdm
from dotenv import load_dotenv
from datetime import datetime
from typing import Union
import csv
from puppy import MarketEnvironment, LLMAgent, RunMode


# set up
load_dotenv()
app = typer.Typer(name="puppy")
warnings.filterwarnings("ignore")


@app.command("sim", help="Start Simulation", rich_help_panel="Simulation")
def sim_func(
    market_data_info_path: str = typer.Option(
        os.path.join("data", "03_model_input", "amzn.pkl"),
        "-mdp",
        "--market-data-path",
        help="The environment data pickle path",
    ),
    start_time: str = typer.Option(
        "2022-08-16", "-st", "--start-time", help="The start time"
    ),
    end_time: str = typer.Option(
        "2022-10-04", "-et", "--end-time", help="The end time"
    ),
    run_mode: str = typer.Option(
        "train", "-rm", "--run-model", help="Run mode: train or test"
    ),
    config_path: str = typer.Option(
        os.path.join("config", "amzn_tgi_config.toml"),
        "-cp",
        "--config-path",
        help="config file path",
    ),
    checkpoint_path: str = typer.Option(
        os.path.join("data", "06_train_checkpoint"),
        "-ckp",
        "--checkpoint-path",
        help="The checkpoint path",
    ),
    result_path: str = typer.Option(
        os.path.join("data", "05_train_model_output"),
        "-rp",
        "--result-path",
        help="The result save path",
    ),
    trained_agent_path: Union[str, None] = typer.Option(
        None,
        "-tap",
        "--trained-agent-path",
        help="Only used in test mode, the path of trained agent",
    ),
    csv_out: Union[str, None] = typer.Option(
        os.path.join("data", "09_results", "sim_results.csv"),
        "--csv-out",
        help="Optional path to write per-step results CSV",
    ),
) -> None:
    # load config
    config = toml.load(config_path)
    # set up logging
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logging_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(
        os.path.join(
            "data",
            "04_model_output_log",
            f'{config["general"]["trading_symbol"]}_run.log',
        ),
        mode="a",
    )
    file_handler.setFormatter(logging_formatter)
    logger.addHandler(file_handler)
    # verify run mode
    if run_mode in {"train", "test"}:
        run_mode_var = RunMode.Train if run_mode == "train" else RunMode.Test
    else:
        raise ValueError("Run mode must be train or test")
    # create environment
    with open(market_data_info_path, "rb") as f:
        env_data_pkl = pickle.load(f)
    environment = MarketEnvironment(
        symbol=config["general"]["trading_symbol"],
        env_data_pkl=env_data_pkl,
        start_date=datetime.strptime(start_time, "%Y-%m-%d").date(),
        end_date=datetime.strptime(end_time, "%Y-%m-%d").date(),
    )
    if run_mode_var == RunMode.Train:
        the_agent = LLMAgent.from_config(config)
    else:
        the_agent = LLMAgent.load_checkpoint(path=os.path.join(trained_agent_path, "agent_1"))  # type: ignore
    # start simulation
    pbar = tqdm(total=environment.simulation_length)
    # prepare CSV writer if requested
    csv_writer = None
    csv_file = None
    if csv_out is not None:
        os.makedirs(os.path.dirname(csv_out), exist_ok=True)
        file_exists = os.path.exists(csv_out) and os.path.getsize(csv_out) > 0
        csv_file = open(csv_out, mode="a", newline="")
        csv_writer = csv.writer(csv_file)
        if not file_exists:
            csv_writer.writerow([
                "date",
                "price",
                "record",
                "investment_decision",
                "summary_reason",
                "short_memory_index",
                "middle_memory_index",
                "long_memory_index",
                "reflection_memory_index",
                "social_memory_index",
            ])
    while True:
        logger.info(f"Step {the_agent.counter}")
        the_agent.counter += 1
        market_info = environment.step()
        logger.info(f"Date {market_info[0]}")
        logger.info(f"Record {market_info[-2]}")
        if market_info[-1]:  # if done break
            break
        the_agent.step(market_info=market_info, run_mode=run_mode_var)  # type: ignore
        # write CSV row if enabled
        if csv_writer is not None and market_info[0] is not None:
            cur_date = market_info[0]
            cur_price = market_info[1]
            cur_record = market_info[-2]
            result = the_agent.reflection_result_series_dict.get(cur_date, {})
            def _first_idx(lst):
                try:
                    return int((lst or [{"memory_index": -1}])[0].get("memory_index", -1))
                except Exception:
                    return -1
            csv_writer.writerow([
                cur_date,
                cur_price,
                cur_record,
                result.get("investment_decision", ""),
                result.get("summary_reason", ""),
                _first_idx(result.get("short_memory_index")),
                _first_idx(result.get("middle_memory_index")),
                _first_idx(result.get("long_memory_index")),
                _first_idx(result.get("reflection_memory_index")),
                _first_idx(result.get("social_memory_index")),
            ])
        pbar.update(1)
        # save checkpoint every time, openai api is not stable
        the_agent.save_checkpoint(path=checkpoint_path, force=True)
        environment.save_checkpoint(path=checkpoint_path, force=True)
    # save result after finish
    the_agent.save_checkpoint(path=result_path, force=True)
    environment.save_checkpoint(path=result_path, force=True)
    # close CSV if opened
    if csv_file is not None:
        csv_file.close()


@app.command(
    "sim-checkpoint",
    help="Start Simulation from checkpoint",
    rich_help_panel="Simulation",
)
def sim_checkpoint(
    checkpoint_path: str = typer.Option(
        os.path.join("data", "06_train_checkpoint"),
        "-ckp",
        "--checkpoint-path",
        help="The checkpoint path",
    ),
    result_path: str = typer.Option(
        os.path.join("data", "05_train_model_output"),
        "-rp",
        "--result-path",
        help="The result save path",
    ),
    config_path: str = typer.Option(
        os.path.join("config", "aapl_tgi_config.toml"),
        "-cp",
        "--config-path",
        help="config file path",
    ),
    run_mode: str = typer.Option(
        "train", "-rm", "--run-model", help="Run mode: train or test"
    ),
) -> None:
    # load config
    config = toml.load(config_path)
    # set up logging
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logging_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(
        os.path.join(
            "data",
            "04_model_output_log",
            f'{config["general"]["trading_symbol"]}_run.log',
        ),
        mode="a",
    )
    file_handler.setFormatter(logging_formatter)
    logger.addHandler(file_handler)
    # verify run mode
    if run_mode in {"train", "test"}:
        run_mode_var = RunMode.Train if run_mode == "train" else RunMode.Test
    else:
        raise ValueError("Run mode must be train or test")
    # load env & agent from checkpoint
    environment = MarketEnvironment.load_checkpoint(
        path=os.path.join(checkpoint_path, "env")
    )
    the_agent = LLMAgent.load_checkpoint(path=os.path.join(checkpoint_path, "agent_1"))
    pbar = tqdm(total=environment.simulation_length)
    # run simulation
    while True:
        logger.info(f"Step {the_agent.counter}")
        the_agent.counter += 1
        market_info = environment.step()
        if market_info[-1]:
            break
        the_agent.step(market_info=market_info, run_mode=run_mode_var)  # type: ignore
        pbar.update(1)
        # save checkpoint every time, openai api is not stable
        the_agent.save_checkpoint(path=checkpoint_path, force=True)
        environment.save_checkpoint(path=checkpoint_path, force=True)
    # save result after finish
    the_agent.save_checkpoint(path=result_path, force=True)
    environment.save_checkpoint(path=result_path, force=True)


if __name__ == "__main__":
    app()
