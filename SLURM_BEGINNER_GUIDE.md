# Complete Beginner's Guide: Running Jupyter Notebooks on SLURM

This guide will walk you through every step of running a Jupyter notebook on the SLURM cluster using the provided scripts. **No prior experience with SLURM or clusters is required!**

## Table of Contents

1. [What is SLURM?](#what-is-slurm)
2. [Prerequisites](#prerequisites)
3. [Accessing the Cluster](#accessing-the-cluster)
4. [Understanding the Project Structure](#understanding-the-project-structure)
5. [Running the Data Exploration Notebook](#running-the-data-exploration-notebook)
6. [Monitoring Your Job](#monitoring-your-job)
7. [Checking Results](#checking-results)
8. [Running the Citation Prediction Notebook](#running-the-citation-prediction-notebook)
9. [Troubleshooting Common Issues](#troubleshooting-common-issues)
10. [Useful Commands Reference](#useful-commands-reference)

---

## What is SLURM?

**SLURM** (Simple Linux Utility for Resource Management) is a job scheduler that manages computing resources on a cluster. Think of it as a system that:

- Takes your job request (like "run this notebook")
- Waits for available resources (GPU, CPU, memory)
- Runs your job when resources are free
- Manages multiple users' jobs fairly

**Why use SLURM?**
- Your notebook might need a GPU or lots of memory
- It can run for hours without you being logged in
- It ensures fair resource sharing among users

---

## Prerequisites

Before you start, make sure you have:

1. **University account** with access to the cluster
2. **SSH access** to the cluster (usually `greatlakes.arc-ts.umich.edu` or similar)
3. **Project files** already on the cluster (or know how to transfer them)
4. **Basic terminal knowledge** (know how to type commands)

**Don't worry if you're not sure about any of these - we'll cover them!**

---

## Accessing the Cluster

### Step 1: Open a Terminal

- **Mac/Linux**: Open "Terminal" application
- **Windows**: Use PuTTY, WSL, or Git Bash

### Step 2: Connect to the Cluster

Type this command (replace `yourusername` with your actual username):

```bash
ssh yourusername@greatlakes.arc-ts.umich.edu
```

**What this does:**
- `ssh` = Secure Shell, a way to connect to remote computers
- `yourusername` = your university login name
- `@greatlakes.arc-ts.umich.edu` = the cluster address

**First time connecting?**
- You'll be asked to accept a security key - type `yes` and press Enter
- You'll be asked for your password - type it (it won't show on screen) and press Enter

**Example:**
```bash
$ ssh santoshd@greatlakes.arc-ts.umich.edu
Password: [type your password - nothing will show]
Last login: Mon Nov 15 10:30:45 2024 from your-computer
[santoshd@gl-login1 ~]$
```

The `$` or `[santoshd@gl-login1 ~]$` is called a "prompt" - it means the computer is waiting for your command.

---

## Understanding the Project Structure

Once you're logged in, you need to find your project. Let's navigate to it:

### Step 1: Find Your Project Directory

```bash
# List files in your home directory
ls

# Or list with details
ls -lh
```

**What you're looking for:**
- A folder called `Kaggle2` or similar
- Or navigate to where you put the project files

### Step 2: Navigate to the Project

```bash
# Go to the project directory
cd Kaggle2

# Or if it's in a different location:
cd /path/to/your/project

# Check you're in the right place
pwd
```

**What these commands do:**
- `cd` = "change directory" (move to a folder)
- `pwd` = "print working directory" (show where you are)

**Example:**
```bash
[santoshd@gl-login1 ~]$ ls
Kaggle2  Documents  Downloads
[santoshd@gl-login1 ~]$ cd Kaggle2
[santoshd@gl-login1 Kaggle2]$ pwd
/home/santoshd/Kaggle2
```

### Step 3: Verify Project Files

Make sure these files exist:

```bash
# Check for the SLURM script
ls -lh src/run_data_exploration.sh

# Check for the notebook
ls -lh src/notebooks/data_exploration.ipynb

# Check for data files
ls -lh data/processed/train.parquet
```

**What to expect:**
- `src/run_data_exploration.sh` should exist and be executable
- `src/notebooks/data_exploration.ipynb` should exist
- `data/processed/train.parquet` should exist (or be in `data/train.parquet`)

---

## Running the Data Exploration Notebook

Now we'll submit the job to SLURM. This is like telling SLURM "please run this notebook when you have resources available."

### Step 1: Update Account Name (If Needed)

**IMPORTANT:** The script is configured to use the `eecs442f25_class` account. If you need to use a different account (like `si670f25_class`), you must edit the script first:

```bash
# Open the script in a text editor
nano src/run_data_exploration.sh

# Find line 4 that says:
#SBATCH --account=eecs442f25_class

# Change it to your account (for example):
#SBATCH --account=si670f25_class

# Save and exit:
# - Press Ctrl+O (to save)
# - Press Enter (to confirm)
# - Press Ctrl+X (to exit)
```

**How to know which account to use:**
- Check with your instructor/TA
- Check your course materials
- Try running with the default and see if you get an account error

### Step 2: Check the Script (Optional but Recommended)

Let's look at what the script will do:

```bash
# View the first few lines to see the job configuration
head -15 src/run_data_exploration.sh
```

**What you'll see:**
```
#!/bin/bash

#SBATCH --job-name=data-explore
#SBATCH --account=eecs442f25_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=8:00:00
#SBATCH --mem=80G
```

**What this means:**
- `--job-name=data-explore`: Your job will be called "data-explore"
- `--account=eecs442f25_class`: Uses this account (billing/resource allocation). **Note:** If you need to use a different account (like `si670f25_class`), you can edit the script: `nano src/run_data_exploration.sh` and change line 4 to `#SBATCH --account=si670f25_class`
- `--partition=gpu`: Requests a GPU node
- `--gpus=1`: Needs 1 GPU
- `--time=8:00:00`: Job can run for up to 8 hours
- `--mem=80G`: Needs 80GB of RAM

### Step 3: Submit the Job

This is the moment! Type:

```bash
sbatch src/run_data_exploration.sh
```

**What happens:**
- SLURM receives your job request
- It assigns a unique job ID
- It prints the job ID to the screen
- Your job enters the queue (waits for resources)

**Example output:**
```bash
[santoshd@gl-login1 Kaggle2]$ sbatch src/run_data_exploration.sh
Submitted batch job 12345678
```

**IMPORTANT:** Write down that job ID (12345678 in the example)! You'll need it to check progress.

### Step 4: Verify Job Submission

Check that your job is in the queue:

```bash
squeue -u $USER
```

**What you'll see:**
```
JOBID     PARTITION  NAME         USER      ST  TIME  NODES NODELIST(REASON)
12345678  gpu        data-explore santoshd  PD  0:00  1     (Resources)
```

**Understanding the status:**
- `PD` = Pending (waiting for resources)
- `R` = Running (currently executing)
- `CG` = Completing (finishing up)
- `(Resources)` = Waiting for GPU/memory to become available

**If you see `R` (Running):** Great! Your job has started.

---

## Monitoring Your Job

Your job might run for hours. Here's how to check on it:

### Method 1: Check Job Status

```bash
# See if your job is still running
squeue -u $USER

# Or check a specific job ID
squeue -j 12345678
```

**What to look for:**
- If the job disappears from the list, it's finished (or failed)
- `ST` column shows status: `R` = running, `PD` = pending

### Method 2: View SLURM Output Log

The script creates log files automatically. Find them:

```bash
# List log files (sorted by newest first)
ls -lht logs/*.out | head -5

# View the most recent output log
tail -f logs/data-explore-12345678.out
```

**What `tail -f` does:**
- Shows the last few lines of the file
- `-f` means "follow" - it keeps updating as new lines are added
- Press `Ctrl+C` to stop watching

**What you'll see:**
```
Creating safe zip file: /tmp/xyz/Kaggle2.zip
Excluding large files and problematic directories...
✓ Zip file created
Running papermill -> /tmp/xyz/runs/data_exploration_executed_20241115.ipynb
Executing Cell 1...
Executing Cell 2...
```

### Method 3: View Notebook Execution Log

For detailed cell-by-cell progress:

```bash
# View notebook execution log
tail -f logs/notebook_execution.log
```

**Note:** If the job uses SLURM_TMPDIR (temporary directory), the log might be in a different location. Check the SLURM output log for the exact path.

### Method 4: View Resource Monitor

See CPU, memory, and GPU usage:

```bash
# View resource monitoring
tail -f logs/resource_monitor.log
```

**What you'll see:**
```
2024-11-15T10:30:45 | RAM: 45G/80G | GPU: 12000/24000MB
2024-11-15T10:31:45 | RAM: 52G/80G | GPU: 15000/24000MB
```

### Method 5: Check Job Details

Get detailed information about your job:

```bash
scontrol show job 12345678
```

**Useful information from this:**
- Which node it's running on
- When it started
- Resource limits
- Exit code (if finished)

---

## Checking Results

Once your job completes, you need to find the results:

### Step 1: Check if Job Completed

```bash
# Check job status (if it's not in the queue, it's done)
squeue -j 12345678

# If it says "Invalid job id", the job is finished
```

### Step 2: Check Exit Status

```bash
# View the end of the output log
tail -50 logs/data-explore-12345678.out
```

**Look for:**
- `✓ Notebook execution completed` = Success!
- `✗ ERROR` = Something went wrong
- Exit code `0` = Success, non-zero = Error

### Step 3: Find Output Files

The notebook saves results to `data/results/`. Check:

```bash
# List result files
ls -lh data/results/

# Check for key output files
ls -lh data/results/X_train.parquet
ls -lh data/results/X_val.parquet
ls -lh data/results/y_train.npy
ls -lh data/results/y_val.npy
```

**Expected output files:**
- `X_train.parquet`, `X_val.parquet`, `X_test.parquet` - Feature matrices
- `y_train.npy`, `y_val.npy` - Labels
- `scibert_X_train.parquet`, `scibert_X_val.parquet`, etc. - Embeddings
- `high_pearson.parquet`, `high_spearman.parquet` - Correlation results

### Step 4: Check the Executed Notebook

The script creates a copy of the notebook with all outputs:

```bash
# Find executed notebook
ls -lht runs/*.ipynb | head -1

# Or if using SLURM_TMPDIR, check the output log for the path
grep "Output:" logs/data-explore-12345678.out
```

---

## Running the Citation Prediction Notebook

After `data_exploration.ipynb` completes successfully, you can run the citation prediction notebook:

### Step 1: Verify Prerequisites

Make sure the data exploration completed and created the required files:

```bash
# Check that required files exist
ls -lh data/results/X_train.parquet
ls -lh data/results/X_val.parquet
ls -lh data/results/y_train.npy
ls -lh data/results/y_val.npy
```

**If files are missing:** The data exploration job may have failed or not completed. Check the logs.

### Step 2: Submit Citation Prediction Job

```bash
sbatch src/run_citation_prediction.sh
```

**Example output:**
```bash
[santoshd@gl-login1 Kaggle2]$ sbatch src/run_citation_prediction.sh
Submitted batch job 12345679
```

### Step 3: Monitor (Same as Before)

```bash
# Check status
squeue -u $USER

# View output
tail -f logs/citation-pred-12345679.out

# View notebook execution
tail -f logs/notebook_execution.log
```

### Step 4: Check for Submission File

The citation prediction notebook should create a `submission.csv` file:

```bash
# Check if submission file was created
ls -lh submission.csv

# Check line count (should be ~100,001 with header)
wc -l submission.csv
```

---

## Troubleshooting Common Issues

### Problem 1: "Permission Denied" When Running Script

**Error:**
```bash
bash: src/run_data_exploration.sh: Permission denied
```

**Solution:**
```bash
# Make the script executable
chmod +x src/run_data_exploration.sh

# Try again
sbatch src/run_data_exploration.sh
```

### Problem 2: Job Stuck in "PD" (Pending) Status

**Why:** No resources available (all GPUs in use)

**Solutions:**
- **Wait:** Your job will start when resources free up
- **Check queue:** `squeue` to see how many jobs are ahead
- **Check partition:** `sinfo -p gpu` to see available resources
- **Reduce requirements:** Edit script to request less memory/time (if possible)

### Problem 3: Job Fails Immediately

**Check the error log:**
```bash
tail -50 logs/data-explore-12345678.err
```

**Common causes:**
- **Missing files:** Data files or notebook not found
- **Wrong account:** Account name incorrect
- **Path issues:** Script can't find files

**Solution:** Read the error message carefully - it usually tells you what's wrong.

### Problem 4: "Module Not Found" Errors

**Error:**
```
ModuleNotFoundError: No module named 'polars'
```

**Why:** Dependencies not installed

**Solution:** The script should install dependencies automatically. If it fails:
1. Check the SLURM output log for installation errors
2. Verify the virtual environment was created
3. Check if pip install failed

### Problem 5: Job Runs Out of Time

**Error:**
```
DUE TO TIME LIMIT
```

**Why:** Job exceeded 8-hour limit

**Solutions:**
- **Increase time limit:** Edit `src/run_data_exploration.sh`, change `--time=8:00:00` to `--time=24:00:00`
- **Reduce data size:** Use smaller sample in the notebook
- **Optimize code:** Check for inefficiencies

### Problem 6: Out of Memory

**Error:**
```
slurmstepd: error: Exceeded step memory limit
```

**Why:** Job needs more than 80GB RAM

**Solutions:**
- **Increase memory:** Edit script, change `--mem=80G` to `--mem=120G` (if allowed)
- **Reduce batch size:** Edit notebook to process smaller chunks
- **Use sampling:** Reduce `SAMPLE_PCT` in notebook

### Problem 7: Can't Find Log Files

**Why:** Logs might be in SLURM_TMPDIR (temporary directory)

**Solution:**
```bash
# Check the SLURM output for log locations
grep -i "log" logs/data-explore-12345678.out

# Or check if job is still running and copy logs
# (Logs in SLURM_TMPDIR are copied back automatically when job finishes)
```

### Problem 8: Notebook Execution Fails

**Check notebook execution log:**
```bash
tail -100 logs/notebook_execution.log
```

**Common issues:**
- **Syntax errors** in notebook cells
- **Missing dependencies** (check installation section in log)
- **File path issues** (notebook can't find data files)

**Solution:** Fix the error in the notebook and resubmit.

---

## Useful Commands Reference

### Job Management

```bash
# Submit a job
sbatch script.sh

# Check your jobs
squeue -u $USER

# Check specific job
squeue -j JOBID

# Cancel a job
scancel JOBID

# Cancel all your jobs
scancel -u $USER

# Get job details
scontrol show job JOBID
```

### File Navigation

```bash
# See where you are
pwd

# List files
ls
ls -lh          # With details
ls -lht         # Sorted by time

# Change directory
cd directory_name
cd ..           # Go up one level
cd ~            # Go to home directory

# Find files
find . -name "*.parquet"
find . -name "*.log"
```

### Viewing Logs

```bash
# View entire file
cat filename

# View last 50 lines
tail -50 filename

# Follow file (updates as it grows)
tail -f filename

# View first 50 lines
head -50 filename

# Search in file
grep "error" filename
grep -i "error" filename    # Case insensitive
```

### File Operations

```bash
# Copy file
cp source destination

# Move/rename file
mv old_name new_name

# Create directory
mkdir directory_name

# Remove file
rm filename

# Remove directory
rm -r directory_name
```

### System Information

```bash
# Check disk space
df -h

# Check your disk usage
du -sh ~

# Check available GPUs
sinfo -p gpu

# Check cluster status
sinfo
```

### Text Editing (if needed)

```bash
# Edit file with nano (beginner-friendly)
nano filename

# In nano:
# - Type to edit
# - Ctrl+O to save
# - Ctrl+X to exit

# Edit file with vim (advanced)
vim filename

# In vim:
# - Press 'i' to enter insert mode
# - Edit text
# - Press Esc, then type ':wq' to save and quit
```

---

## Step-by-Step Checklist

Use this checklist for your first run:

### Before Submission
- [ ] Logged into cluster via SSH
- [ ] Navigated to project directory (`cd Kaggle2`)
- [ ] Verified script exists (`ls src/run_data_exploration.sh`)
- [ ] Verified notebook exists (`ls src/notebooks/data_exploration.ipynb`)
- [ ] Verified data files exist (`ls data/processed/train.parquet`)

### Submitting Job
- [ ] Submitted job (`sbatch src/run_data_exploration.sh`)
- [ ] Wrote down job ID
- [ ] Verified job in queue (`squeue -u $USER`)

### Monitoring
- [ ] Checked job status periodically
- [ ] Viewed output log (`tail -f logs/data-explore-JOBID.out`)
- [ ] Checked for errors (`tail logs/data-explore-JOBID.err`)

### After Completion
- [ ] Verified job completed successfully
- [ ] Checked output files exist (`ls data/results/`)
- [ ] Reviewed executed notebook (if available)
- [ ] Checked for any error messages

---

## Getting Help

If you're stuck:

1. **Read the error messages** - They usually tell you what's wrong
2. **Check the logs** - Start with the SLURM output log
3. **Ask your instructor/TA** - They can help with cluster-specific issues
4. **Check SLURM documentation** - `man sbatch`, `man squeue`, etc.

**Remember:** Everyone makes mistakes! Don't be afraid to ask for help.

---

## Quick Start Summary

For experienced users who just need a reminder:

```bash
# 1. Connect
ssh username@greatlakes.arc-ts.umich.edu

# 2. Navigate
cd Kaggle2

# 3. Submit
sbatch src/run_data_exploration.sh
# Note the job ID!

# 4. Monitor
squeue -u $USER
tail -f logs/data-explore-JOBID.out

# 5. Check results
ls data/results/
```

---

**Good luck with your job!** 🚀

