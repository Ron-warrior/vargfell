# Putting this repository on GitHub

You only need to upload the files. GitHub Actions then builds the APK and the native binaries by
itself (Actions tab → **build**). No secrets or settings are needed.

This repository has 81 files in 30 folders, including **hidden** ones that start with a
dot: `.github/` (the build workflow: without it nothing gets built), `.cargo/` (CPU flags for
the Snapdragon build) and `.gitignore`.

## Option A: GitHub website (no tools)

1. Create a new, **empty** repository named `vargfell` (don't add a README, license or
   .gitignore: they're included here).
2. On the empty repository page, click **uploading an existing file**.
3. Unzip `vargfell-repo.zip`. Open the unzipped folder, select **everything inside it**
   (not the folder itself) and drag it onto the upload page. Use Chrome, Edge or Firefox:
   they upload whole folders.
   - **macOS Finder hides dot-folders**: press `Cmd + Shift + .` first so `.github`, `.cargo`
     and `.gitignore` are visible and get selected. On Windows, enable *View → Hidden items*.
4. Check the list before committing: `.github/workflows/build.yml` must be in it. If your
   browser skipped it, upload it separately: **Add file → Create new file**, type the name
   `.github/workflows/build.yml`, paste the file's contents, commit.
5. Click **Commit changes**. The build starts within a minute (Actions tab).

GitHub's web upload takes at most **100 files per commit**; this repository is below that, so one
drag is enough. If you ever add files and go over 100, upload in two batches (for example
`android/` first, then the rest).

## Option B: GitHub Desktop

File → Add local repository → choose the unzipped folder → *create a repository* → Publish
repository → name `vargfell`. Hidden folders are included automatically.

## Option C: git command line

```bash
unzip vargfell-repo.zip -d vargfell && cd vargfell
git init -b main
git add .
git commit -m "Vargfell 0.1.0"
git remote add origin https://github.com/<your-user>/vargfell.git
git push -u origin main
```

## Getting the APK

- Every push: Actions → the run → **Artifacts** → `vargfell-apk`.
- A GitHub Release with the APK and binaries: create a tag starting with `v`. On the website:
  **Releases → Draft a new release → Choose a tag → type `v0.1.0` → Create new tag → Publish**.
  The workflow attaches the files to that release a few minutes later. (With git:
  `git tag v0.1.0 && git push origin v0.1.0`.)

Optional: a permanent signing key (README → *Signing*).
