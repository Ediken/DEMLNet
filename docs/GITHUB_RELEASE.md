# GitHub publication checklist

1. Confirm the coauthor names in [CITATION.cff](../CITATION.cff), the code and weights' release rights, and the MIT terms. Add the final article citation once its bibliographic record is available.
2. If the manuscript is under double-blind review, follow the venue's policy on public links and anonymized supplementary material.
3. Review the files for the first commit. The repository should contain only source, configuration, tests, documentation, CI and the two tensor-only checkpoints.
4. After publishing, check GitHub Actions and create a versioned release tag.

An empty GitHub repository is sufficient. For a local repository on `main`, use:

```bash
git status --short --untracked-files=all
git add .
git commit -m "Release DEMLNet implementation"
git remote add origin REPOSITORY_URL
git push -u origin main
```

Use the actual remote URL in place of `REPOSITORY_URL`.

The release documents its software checks and comparison limitations in the [reproducibility guide](REPRODUCIBILITY.md). The organization follows the artifact, data access and attribution practices in the [CVPR author guidelines](https://cvpr.thecvf.com/Conferences/2026/AuthorGuidelines), [ECCV suggested practices](https://eccv.ecva.net/Conferences/2026/AuthorPractices) and [IEEE Computer Society reproducibility report](https://ieeecs-media.computer.org/media/tech-news/reproducibility-report-092021.pdf#page=2).
