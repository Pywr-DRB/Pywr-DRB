"""
Run Pywr-DRB with regression_disagg flow prediction mode using pub_nhmv10_BC_withObsScaled,
then plot BlueMarsh and Beltzville reservoir storages vs observations.
"""

import pywrdrb
import matplotlib.pyplot as plt
import os

wd = os.path.dirname(os.path.abspath(__file__))

# Build model with regression_disagg (default) prediction mode
mb = pywrdrb.ModelBuilder(
    inflow_type="pub_nhmv10_BC_withObsScaled",
    start_date="2009-10-01",
    end_date="2023-12-31",
    options={"flow_prediction_mode": "regression_disagg"},
)
mb.make_model()

model_filename = os.path.join(wd, "regression_disagg_model.json")
mb.write_model(model_filename)

# Load and run
model = pywrdrb.Model.load(model_filename)
output_filename = os.path.join(wd, "regression_disagg_output.hdf5")
recorder = pywrdrb.OutputRecorder(
    model=model,
    output_filename=output_filename,
    parameters=[p for p in model.parameters if p.name],
)
print("Running simulation...")
stats = model.run()
print("Done.")

# Load simulated results
data = pywrdrb.Data()
data.load_output(output_filenames=[output_filename], results_sets=["res_storage"])
df_sim = data.res_storage["regression_disagg_output"][0]

# Load observations
data.load_observations(results_sets=["res_storage"])
df_obs = data.res_storage["obs"][0]

# Trim obs to simulation period
df_obs = df_obs.loc["2009-10-01":"2023-12-31"]

# Plot
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

for ax, res, label in zip(
    axes,
    ["blueMarsh", "beltzvilleCombined"],
    ["Blue Marsh", "Beltzville"],
):
    df_sim[res].plot(ax=ax, label="Simulated", color="tab:blue")
    if res in df_obs.columns:
        df_obs[res].plot(ax=ax, label="Observed", color="tab:orange", alpha=0.8)
    ax.set_ylabel("Storage (MG)")
    ax.set_title(label)
    ax.legend(loc="lower left")

axes[-1].set_xlabel("Date")
plt.suptitle("Regression Disagg — pub_nhmv10_BC_withObsScaled", y=1.0)
plt.tight_layout()
plt.savefig(os.path.join(wd, "bluemarsh_beltzville_storage.png"), dpi=150)
plt.show()
