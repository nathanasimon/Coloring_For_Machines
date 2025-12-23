# How to Publish to GitHub

Your code is ready for GitHub! Follow these steps to publish it online.

## Step 1: Initialize Git Repository

```bash
cd /Users/nathansimon/PhilofColor
git init
```

## Step 2: Add All Files

```bash
git add .
```

## Step 3: Make Initial Commit

```bash
git commit -m "Initial commit: Illuminant estimation with relational features on SimpleCube++"
```

## Step 4: Create GitHub Repository

1. Go to https://github.com/new
2. Repository name: `illuminant-estimation` (or your preferred name)
3. Description: "Illuminant estimation using relational features based on Chirimuuta's theory"
4. Choose Public or Private
5. **DO NOT** check "Initialize with README" (we already have one)
6. Click "Create repository"

## Step 5: Connect and Push

After creating the repository, GitHub will show you commands. Use these:

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your actual GitHub username and repository name.

## Step 6: Verify

After pushing, your repository will be available at:
```
https://github.com/YOUR_USERNAME/YOUR_REPO_NAME
```

## What Will Be Published

✅ All code files (notebooks, Python scripts)
✅ README.md with documentation
✅ SETUP.md with setup instructions
✅ requirements.txt
✅ .gitignore (excludes sensitive files)

❌ NOT included (via .gitignore):
- SimpleCube++ dataset (too large, users download separately)
- Model checkpoints (*.pth files)
- API keys and secrets
- Results files (*.npy)

## Quick One-Liner Setup

If you want to do it all at once:

```bash
cd /Users/nathansimon/PhilofColor
git init
git add .
git commit -m "Initial commit: Illuminant estimation with relational features"
# Then create repo on GitHub and run:
# git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
# git branch -M main
# git push -u origin main
```

## Need Help?

- GitHub Docs: https://docs.github.com/en/get-started/quickstart/create-a-repo
- Git Basics: https://git-scm.com/book/en/v2/Getting-Started-First-Time-Git-Setup

