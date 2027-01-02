# From Go mimir to the Rust crate

mimir was written in Go up to v0.6.0. This table says where each of its
1,498 public functions, methods and types is now. `cargo doc` checks that
every Rust name in it exists. The list of Go names comes from Go's own parser.

What works differently everywhere:

- **Errors.** Every function returns a `Result`. Go's tensors carried an error
  along (`Tensor.Err`).
- **Options.** Go's `WithX` functions and option structures are methods or
  fields of the model: `tree.MaxDepth(6)` is `.max_depth(6)`.
- **Tensors.** A tape (`tensor::Tape`) computes at once and differentiates; an
  engine (`engine::Engine`) plans first and runs on GPUs as well. Most of Go's
  tensor methods are on both.
- **Saved models.** `ml::Export` writes any model for tables to a `.mim` file,
  `ml::Restore` reads it as its own type, and `ml::TableModel` reads any. They
  take the place of Go's `Shape`, `Module` and `NewModule`.
- **Threads.** Go's `Workers` options are gone. The threads are looma's:
  `looma::with_max_threads` limits them for a piece of work, and
  `looma::ThreadPool` makes a pool of its own.
- **Progress.** `watch::with` shows the progress of any fit and can stop it.
- **Random numbers.** `random::Rng::manual_seed`, `random::Rng::layer_seed`
  and `random::Pcg` give the numbers of Go's generators for the same seed. Forests, boosted trees and k-means draw in
  another order, because their algorithms are others, so a seed gives another
  model there than in Go. So do the first weights of whole picture networks.
- **Recurrent layers** take `[batch, time, features]`.
- **Groups of GPUs** copy directly from card to card. NVIDIA's NCCL library is
  not used.

Text after a semicolon is a note.

## audio

| Go | Rust |
| :--- | :--- |
| `Classifier`, `NewClassifier` | [`audio::AudioClassifier`] |
| `Classifier.Features` | [`audio::AudioClassifier::features`] |
| `Classifier.Forward` | [`audio::AudioClassifier::forward`] |
| `Classifier.Width` | [`audio::AudioClassifier::width`] |
| `Classifier.SetHead` | [`audio::AudioClassifier::set_head`] |
| `Classifier.HeadParameters` | [`audio::AudioClassifier::head_params`] |
| `Mel` | [`audio::Mel`] |
| `Mel.Frames` | [`audio::Mel::frames`] |
| `Spectrogram` | [`audio::Spectrogram`] |
| `Filterbank` | [`audio::filterbank`] |
| `MelSpectrogram`, `NewMelSpectrogram` | [`audio::MelSpectrogram`] |
| `MelSpectrogram.Config` | [`audio::MelSpectrogram::config`] |
| `MelSpectrogram.Forward` | [`audio::MelSpectrogram::forward_into`] |
| `MFCC` | [`audio::Mfcc`] |
| `Clip` | [`audio::Clip`] |
| `Clip.Seconds` | [`audio::Clip::seconds`] |
| `ReadWAV` | [`audio::Clip::read_wav`] |
| `WriteWAV` | [`audio::Clip::write_wav`] |
| `Clip.Resample` | [`audio::Clip::resample`] |
| `Clip.Fit` | [`audio::Clip::fit`] |

## audio/whisper

| Go | Rust |
| :--- | :--- |
| `Recording` | [`audio::Recording`] |
| `TeachOptions` | [`audio::WhisperTeaching`] |
| `Teach` | [`audio::teach_whisper`] |
| `MelFilters` | [`audio::whisper_mel_filters`] |
| `Model.LogMel` | [`audio::Whisper::spectrogram_into`] |
| `Options` | [`audio::Speech`] |
| `Segment` | [`audio::Segment`] |
| `Transcript` | [`audio::Transcript`] |
| `Transcript.Text` | [`audio::Transcript::text`] |
| `Model.Transcribe` | [`audio::Whisper::transcribe`] |
| `Config` | [`audio::WhisperConfig`] |
| `Config.Samples` | [`audio::WhisperConfig::samples`] |
| `Config.Frames` | [`audio::WhisperConfig::frames`] |
| `Model` | [`audio::Whisper`] |
| `Load` | [`audio::Whisper::open`] |
| `Model.Multilingual` | [`audio::Whisper::multilingual`] |
| `Model.Languages` | [`audio::Whisper::languages`] |
| `Model.Encode` | [`audio::Whisper::hear`] |
| `Model.Logits` | [`audio::Whisper::feed`] |

## automl

| Go | Rust |
| :--- | :--- |
| `Option` | [`automl::AutoMl`] |
| `Trials` | [`automl::AutoMl::trials`] |
| `Folds` | [`automl::AutoMl::folds`] |
| `Classes` | [`automl::AutoMl::n_classes`] |
| `Seed` | [`automl::AutoMl::seed`] |
| `Budget` | [`automl::AutoMl::budget`] |
| `Families` | [`automl::AutoMl::families`] |
| `Progress` | [`watch::with`] |
| `Workers` | see "Threads" |
| `Candidate` | [`automl::Candidate`] |
| `Candidate.String` | [`automl::Candidate`]; its `Display` |
| `Trial` | [`automl::Trial`] |
| `Result` | [`automl::AutoMlResult`] |
| `Search` | [`automl::AutoMl::search_classifier`], [`automl::AutoMl::search_regressor`] |
| `Stack` | [`automl::AutoMl::stack`] |
| `Blend` | [`automl::AutoModel`] |
| `Blend.Predict` | [`automl::AutoModel::predict`] |
| `StackModule`, `NewStackModule`, `StackOf` | [`automl::AutoModel::members`]; `to_mim` of a blend writes the members and their weights, and `TableModel` runs them |
| `StackModule.Forward` | [`ml::TableModel::answers`] |

## backend

| Go | Rust |
| :--- | :--- |
| `AttentionShape`, `NewAttentionShape`, `AttentionShape.Group`, `AttentionShape.Batches`, `AttentionShape.OutShape`, `AttentionShape.LSEShape`, `AttentionShape.QShape`, `AttentionShape.KShape`, `AttentionShape.VShape`, `AttentionShape.Size`, `AttentionShape.GradSize`, `AttentionShape.SplitHeads` | [`engine::Engine::attention`] |
| `DType`, `DType.Size`, `DType.IsFloat`, `DType.String`, `DType.IsQuantized` | [`engine::DType`] |
| `Buffer`, `Buffer.DType`, `Buffer.Len`, `Backend`, `Backend.Name`, `Backend.Alloc`, `Backend.Free`, `Backend.Upload`, `Backend.Download`, `Backend.Run`, `Backend.Sync`, `Kernel`, `Attrs`, `Instr`, `NumElements`, `Batch`, `Batcher`, `Batcher.RunBatch`, `Kernel.AppendArgs`, `CheckRun`, `Op.RunsElementwise`, `Coalesce`, `Asynchronous`, `Asynchronous.Asynchronous`, `FactorParts`, `Op`, `Op.String`, `Op.IsUnary`, `Op.IsSpecial`, `Op.IsBinary`, `Op.IsElementwise`, `Op.IsReduce`, `Op.IsView`, `View`, `Contiguous`, `ContiguousStrides`, `View.Size`, `View.IsContiguous`, `View.Permute`, `View.Expand`, `View.Shrink`, `View.Flip`, `View.Reshape` | [`engine::Engine`] |
| `Reduction`, `Reduction.String`, `CollectiveKind`, `CollectiveKind.String`, `Collective`, `Communicator`, `Communicator.Backends`, `Communicator.Run`, `Communicator.Close`, `Grouper`, `Grouper.Group`, `PeerCopier`, `PeerCopier.CopiesFrom`, `PeerCopier.CopyPeer`, `CheckCollectives` | [`engine::Group`] |
| `Convolver`, `Convolver.ConvParts`, `WindowChooser`, `WindowChooser.Windowed`, `Conv`, `Conv.Rows`, `Conv.Cols`, `Conv.Part`, `ConvOf` | [`engine::Engine::conv`] |
| `Combine`, `Combine.String` | [`engine::Engine::scatter`] |
| `Pooler`, `Pooler.Pools` | [`engine::Engine::max_pool`] |
| `DType.BlockSize` | [`tensor::quant::QType::block_size`] |
| `DType.BlockBytes` | [`tensor::quant::QType::block_bytes`] |
| `DType.Bytes` | [`tensor::quant::QType::bytes`] |

## backend/cpu

| Go | Rust |
| :--- | :--- |
| `SetMatMulBFloat16` | [`tensor::set_matmul_bf16`] |
| `MatMulBFloat16` | [`tensor::matmul_bf16`] |
| `Backend.Group`, `Stream.Group`, `Stream.CopiesFrom`, `Stream.CopyPeer` | [`engine::Group`] |
| `Backend.ConvParts`, `Backend`, `New`, `Backend.Name`, `Backend.Alloc`, `Backend.Free`, `Backend.Upload`, `Backend.Download`, `Backend.Sync`, `Backend.Pools`, `Backend.Run` | [`engine::Device::Cpu`] |
| `OffHeapBytes`, `CachedMapBytes` | [`engine::Engine::memory`] |
| `Wrap`, `WrapFunc` | [`engine::Engine::mapped`] |
| `Stream`, `NewStream`, `Stream.Name`, `Stream.Workers`, `Stream.Asynchronous`, `Stream.Alloc`, `Stream.Free`, `Stream.Upload`, `Stream.Download`, `Stream.Sync`, `Stream.Run`, `Stream.RunBatch` | [`engine::Group`], [`engine::Mesh`]; each of their processors computes on its own |

## backend/cuda

| Go | Rust |
| :--- | :--- |
| `Backend.RunBatch`, `Backend.ConvParts`, `Backend.Windowed`, `Backend`, `Backend.Name`, `Backend.DeviceName`, `Backend.Alloc`, `Backend.Free`, `Backend.Upload`, `Backend.Download`, `Backend.Sync`, `Backend.Run`, `Backend.Asynchronous` | [`engine::Device::Cuda`] |
| `New`, `NewDevice` | [`engine::Engine::on`] |
| `DeviceCount` | [`engine::gpus`] |
| `Backend.Group`, `Backend.CopiesFrom`, `Backend.CopyPeer` | [`engine::Group`] |

## backend/metal

| Go | Rust |
| :--- | :--- |
| `Backend.RunBatch`, `Backend.ConvParts`, `Backend`, `Backend.Name`, `Backend.DeviceName`, `Backend.Alloc`, `Backend.Free`, `Backend.Upload`, `Backend.Download`, `Backend.Sync`, `Backend.Run` | [`engine::Device::Metal`] |
| `New` | [`engine::Engine::on`] |

## backend/rocm

| Go | Rust |
| :--- | :--- |
| `Backend.RunBatch`, `Backend.ConvParts`, `Backend.Windowed`, `Backend`, `Backend.Name`, `Backend.DeviceName`, `Backend.Alloc`, `Backend.Free`, `Backend.Upload`, `Backend.Download`, `Backend.Sync`, `Backend.Run` | [`engine::Device::Rocm`] |
| `New` | [`engine::Engine::on`] |

## bayes

| Go | Rust |
| :--- | :--- |
| `Model` | [`ml::FittedGaussianNb`], [`ml::FittedMultinomialNb`], [`ml::FittedBernoulliNb`] |
| `Option` | [`ml::GaussianNb`]; its methods, and those of the other two |
| `VarSmoothing` | [`ml::GaussianNb::var_smoothing`] |
| `Alpha` | [`ml::MultinomialNb::alpha`], [`ml::BernoulliNb::alpha`] |
| `Binarize` | [`ml::BernoulliNb::binarize`] |
| `Classes` | [`ml::GaussianNb::n_classes`] |
| `Priors` | [`ml::GaussianNb::priors`], [`ml::MultinomialNb::priors`], [`ml::BernoulliNb::priors`] |
| `Gaussian` | [`ml::GaussianNb::fit`] |
| `Multinomial` | [`ml::MultinomialNb::fit`] |
| `Bernoulli` | [`ml::BernoulliNb::fit`] |
| `Model.LogLikelihood` | [`ml::FittedGaussianNb::joint_log_likelihood`], [`ml::FittedMultinomialNb::joint_log_likelihood`], [`ml::FittedBernoulliNb::joint_log_likelihood`] |
| `Model.Predict` | [`ml::FittedGaussianNb::predict_proba`] |
| `Shape`, `Module`, `NewModule`, `Model.Shape`, `Model.Module`, `Module.Shape` | [`ml::Export`], [`ml::Restore`] |
| `Module.Forward` | [`ml::TableModel::answers`] |

## cluster

| Go | Rust |
| :--- | :--- |
| `Merge` | [`ml::Merge`] |
| `Linkage` | [`ml::FittedAgglomerative`]; how groups are joined is `ml::Linkage` |
| `Linkage.K` | [`ml::FittedAgglomerative::n_clusters`] |
| `Agglomerative` | [`ml::AgglomerativeClustering::fit`] |
| `Linkage.Centers` | [`ml::FittedAgglomerative::centers`] |
| `Linkage.Cut` | [`ml::FittedAgglomerative::cut`] |
| `Linkage.Assign` | [`ml::FittedAgglomerative::labels`] |
| `Linkage.Heights` | [`ml::Merge::distance`] |
| `Density` | [`ml::FittedDbscan`] |
| `DBSCAN` | [`ml::Dbscan::fit`] |
| `Density.Assign` | [`ml::DbscanGroups::predict`] |
| `Option` | [`ml::KMeans`]; its methods, and those of the others |
| `Inits` | [`ml::KMeans::n_init`], [`ml::GaussianMixture::n_init`] |
| `MaxIter` | [`ml::KMeans::max_iter`], [`ml::GaussianMixture::max_iter`] |
| `Tolerance` | [`ml::KMeans::tol`], [`ml::GaussianMixture::tol`] |
| `Seed` | [`random::Rng::seed_from_u64`]; `fit` takes the generator |
| `Workers` | see "Threads" |
| `MinRows` | [`ml::Dbscan::new`]; its second argument |
| `Means` | [`ml::FittedKMeans`] |
| `Means.K` | [`ml::FittedKMeans::output_cols`] |
| `KMeans` | [`ml::KMeans::fit`] |
| `Means.Assign` | [`ml::FittedKMeans::predict`] |
| `Means.Predict` | [`ml::FittedKMeans::transform`] |
| `Outliers` | [`ml::FittedLof`] |
| `LocalOutlier` | [`ml::LocalOutlierFactor::fit`] |
| `Outliers.Score` | [`ml::FittedLof::score_samples_into`] |
| `OutlierShape`, `OutlierModule`, `NewOutlierModule`, `Outliers.Shape`, `Outliers.Module`, `OutlierModule.Shape`, `Module`, `Shape`, `NewModule`, `Means.Shape`, `Means.Module`, `Mixture.Shape`, `Mixture.Module`, `Module.Shape` | [`ml::Export`], [`ml::Restore`] |
| `OutlierModule.Forward`, `Module.Forward` | [`ml::TableModel::answers`] |
| `Mixture` | [`ml::FittedGaussianMixture`] |
| `Mixture.K` | [`ml::FittedGaussianMixture::n_classes`] |
| `GaussianMixture` | [`ml::GaussianMixture::fit`] |
| `Mixture.Probabilities`, `Mixture.Predict` | [`ml::FittedGaussianMixture::predict_proba`] |
| `Mixture.Assign` | [`ml::FittedGaussianMixture::predict`] |
| `Mixture.LogDensity` | [`ml::FittedGaussianMixture::score_samples_into`] |
| `Silhouette`, `Means.Silhouette` | [`metrics::silhouette_score`] |

## data

| Go | Rust |
| :--- | :--- |
| `Batch` | [`data::Batch`] |
| `Dataset` | [`data::Dataset`] |
| `Dataset.All` | [`data::Dataset::next`] |
| `Option` | [`data::Stream`]; its methods, and those of `data::Tensors` |
| `BatchSize` | [`data::Stream::batch`], [`data::Tensors::batch`] |
| `Shuffle` | [`data::Stream::shuffle`], [`data::Tensors::shuffle`] |
| `InOrder` | [`data::Stream::new`], [`data::Tensors::new`]; the order unless `shuffle` is asked for |
| `DropLast` | [`data::Stream::drop_last`], [`data::Tensors::drop_last`] |
| `Tensors`, `FromTensors` | [`data::Tensors`] |
| `Tensors.Len` | [`data::Tensors::len`] |
| `Tensors.Batches` | [`data::Tensors::batches`] |
| `Tensors.SetEpoch` | [`data::Tensors::start`] |
| `Tensors.All` | [`data::Tensors::next`] |
| `Source` | [`data::Source`] |
| `Source.Shards` | [`data::Source::shards`] |
| `Source.Features` | [`data::Source::features`] |
| `Source.Open` | [`data::Source::open`] |
| `Rows` | [`data::Rows`] |
| `Rows.Read` | [`data::Rows::read`] |
| `Rows.Close` | [`data::Rows`]; dropping it |
| `Shard`, `Slices`, `FromSlices` | [`data::Slices`] |
| `Slices.Shards` | [`data::Slices::shards`] |
| `Slices.Features` | [`data::Slices::features`] |
| `Slices.Open` | [`data::Slices::open`] |
| `Stats` | [`data::Stats`] |
| `Statistics` | [`data::Stats::of`] |
| `Prefetch` | [`data::Stream::prefetch`] |
| `ShuffleBuffer` | [`data::Stream::shuffle_buffer`] |
| `ClassTargets` | [`data::Stream::classes`] |
| `Normalize` | [`data::Stream::normalize`] |
| `Stream`, `NewStream` | [`data::Stream`] |
| `Stream.Features` | [`data::Batch::shape`] |
| `Stream.SetEpoch` | [`data::Stream::start`] |
| `Stream.All` | [`data::Stream::next`] |

## data/datasets

| Go | Rust |
| :--- | :--- |
| `Table` | [`data::Table`] |
| `CSVOption` | [`data::read_csv`]; its arguments |
| `Classes` | [`data::Classes`] |
| `With` | [`data::Tensors`]; its methods |
| `CSV` | [`data::read_csv`] |
| `Mapped` | [`data::MappedTensors`] |
| `MNIST` | [`data::mnist`] |
| `DownloadMNIST` | [`data::download_mnist`] |
| `ParquetShards` | [`data::ParquetShards`] |
| `CSVShards` | [`data::CsvShards`] |
| `Synthetic` | [`data::Synthetic`] |

## decompose

| Go | Rust |
| :--- | :--- |
| `Components` | [`ml::FittedPca`] |
| `Components.K` | [`ml::FittedPca::output_cols`] |
| `PCA` | [`ml::Pca`] |
| `Components.Transform` | [`ml::FittedPca::transform`] |
| `Components.Inverse` | [`ml::FittedPca::inverse_transform`] |
| `Components.Ranked` | [`ml::FittedPca::ranked`] |

## distributions

| Go | Rust |
| :--- | :--- |
| `Uniform`, `NewUniform` | [`distributions::tape::Uniform`] |
| `Uniform.RSample` | [`distributions::tape::Uniform::rsample`] |
| `Uniform.Sample` | [`distributions::tape::Uniform::sample`] |
| `Uniform.LogProb` | [`distributions::tape::Uniform::log_prob`] |
| `Uniform.Entropy` | [`distributions::tape::Uniform::entropy`] |
| `Uniform.Mean` | [`distributions::tape::Uniform::mean`] |
| `Uniform.Variance` | [`distributions::tape::Uniform::variance`] |
| `Exponential`, `NewExponential` | [`distributions::tape::Exponential`] |
| `Exponential.RSample` | [`distributions::tape::Exponential::rsample`] |
| `Exponential.Sample` | [`distributions::tape::Exponential::sample`] |
| `Exponential.LogProb` | [`distributions::tape::Exponential::log_prob`] |
| `Exponential.Entropy` | [`distributions::tape::Exponential::entropy`] |
| `Exponential.Mean` | [`distributions::tape::Exponential::mean`] |
| `Exponential.Variance` | [`distributions::tape::Exponential::variance`] |
| `Laplace`, `NewLaplace` | [`distributions::tape::Laplace`] |
| `Laplace.RSample` | [`distributions::tape::Laplace::rsample`] |
| `Laplace.Sample` | [`distributions::tape::Laplace::sample`] |
| `Laplace.LogProb` | [`distributions::tape::Laplace::log_prob`] |
| `Laplace.Entropy` | [`distributions::tape::Laplace::entropy`] |
| `Laplace.Mean` | [`distributions::tape::Laplace::mean`] |
| `Laplace.Variance` | [`distributions::tape::Laplace::variance`] |
| `Bernoulli`, `NewBernoulli` | [`distributions::tape::Bernoulli`] |
| `NewBernoulliLogits` | [`distributions::tape::Bernoulli::from_logits`] |
| `Bernoulli.Sample` | [`distributions::tape::Bernoulli::sample`] |
| `Bernoulli.LogProb` | [`distributions::tape::Bernoulli::log_prob`] |
| `Bernoulli.Entropy` | [`distributions::tape::Bernoulli::entropy`] |
| `Bernoulli.Mean` | [`distributions::tape::Bernoulli::mean`] |
| `Bernoulli.Variance` | [`distributions::tape::Bernoulli::variance`] |
| `Categorical`, `NewCategorical` | [`distributions::tape::Categorical`] |
| `NewCategoricalLogits` | [`distributions::tape::Categorical::from_logits`] |
| `Categorical.Sample` | [`distributions::tape::Categorical::sample`] |
| `Categorical.LogProb` | [`distributions::tape::Categorical::log_prob`] |
| `Categorical.Entropy` | [`distributions::tape::Categorical::entropy`] |
| `Categorical.Mean` | [`distributions::tape::Categorical::mean`] |
| `Categorical.Variance` | [`distributions::tape::Categorical::variance`] |
| `Poisson`, `NewPoisson` | [`distributions::tape::Poisson`] |
| `Poisson.Sample` | [`distributions::tape::Poisson::sample`] |
| `Poisson.LogProb` | [`distributions::tape::Poisson::log_prob`] |
| `Poisson.Entropy` | [`distributions::tape::Poisson::entropy`] |
| `Poisson.Mean` | [`distributions::tape::Poisson::mean`] |
| `Poisson.Variance` | [`distributions::tape::Poisson::variance`] |
| `Distribution` | [`distributions::tape::Distribution`] |
| `Distribution.BatchShape` | [`distributions::tape::Distribution::batch_shape`] |
| `Distribution.EventShape` | [`distributions::tape::Distribution::event_shape`] |
| `Distribution.Sample` | [`distributions::tape::Distribution::sample`] |
| `Distribution.LogProb` | [`distributions::tape::Distribution::log_prob`] |
| `Distribution.Entropy` | [`distributions::tape::Distribution::entropy`] |
| `Distribution.Mean` | [`distributions::tape::Distribution::mean`] |
| `Distribution.Variance` | [`distributions::tape::Distribution::variance`] |
| `Reparameterized` | [`distributions::tape::Reparameterized`] |
| `Reparameterized.RSample` | [`distributions::tape::Reparameterized::rsample`] |
| `Gamma`, `NewGamma` | [`distributions::tape::Gamma`] |
| `Gamma.RSample` | [`distributions::tape::Gamma::rsample`] |
| `Gamma.Sample` | [`distributions::tape::Gamma::sample`] |
| `Gamma.LogProb` | [`distributions::tape::Gamma::log_prob`] |
| `Gamma.Entropy` | [`distributions::tape::Gamma::entropy`] |
| `Gamma.Mean` | [`distributions::tape::Gamma::mean`] |
| `Gamma.Variance` | [`distributions::tape::Gamma::variance`] |
| `Dirichlet`, `NewDirichlet` | [`distributions::tape::Dirichlet`] |
| `Dirichlet.RSample` | [`distributions::tape::Dirichlet::rsample`] |
| `Dirichlet.Sample` | [`distributions::tape::Dirichlet::sample`] |
| `Dirichlet.LogProb` | [`distributions::tape::Dirichlet::log_prob`] |
| `Dirichlet.Entropy` | [`distributions::tape::Dirichlet::entropy`] |
| `Dirichlet.Mean` | [`distributions::tape::Dirichlet::mean`] |
| `Dirichlet.Variance` | [`distributions::tape::Dirichlet::variance`] |
| `Beta`, `NewBeta` | [`distributions::tape::Beta`] |
| `Beta.RSample` | [`distributions::tape::Beta::rsample`] |
| `Beta.Sample` | [`distributions::tape::Beta::sample`] |
| `Beta.LogProb` | [`distributions::tape::Beta::log_prob`] |
| `Beta.Entropy` | [`distributions::tape::Beta::entropy`] |
| `Beta.Mean` | [`distributions::tape::Beta::mean`] |
| `Beta.Variance` | [`distributions::tape::Beta::variance`] |
| `KL` | [`distributions::tape::kl`] |
| `Normal`, `NewNormal` | [`distributions::tape::Normal`] |
| `Normal.RSample` | [`distributions::tape::Normal::rsample`] |
| `Normal.Sample` | [`distributions::tape::Normal::sample`] |
| `Normal.LogProb` | [`distributions::tape::Normal::log_prob`] |
| `Normal.Entropy` | [`distributions::tape::Normal::entropy`] |
| `Normal.Mean` | [`distributions::tape::Normal::mean`] |
| `Normal.Variance` | [`distributions::tape::Normal::variance`] |
| `Normal.CDF` | [`distributions::tape::Normal::cdf`] |
| `Normal.ICDF` | [`distributions::tape::Normal::icdf`] |
| `MultivariateNormal`, `NewMultivariateNormal` | [`distributions::tape::MultivariateNormal`] |
| `NewMultivariateNormalCovariance` | [`distributions::tape::MultivariateNormal::with_covariance`] |
| `MultivariateNormal.RSample` | [`distributions::tape::MultivariateNormal::rsample`] |
| `MultivariateNormal.Sample` | [`distributions::tape::MultivariateNormal::sample`] |
| `MultivariateNormal.LogProb` | [`distributions::tape::MultivariateNormal::log_prob`] |
| `MultivariateNormal.Entropy` | [`distributions::tape::MultivariateNormal::entropy`] |
| `MultivariateNormal.Mean` | [`distributions::tape::MultivariateNormal::mean`] |
| `MultivariateNormal.Variance` | [`distributions::tape::MultivariateNormal::variance`] |

## forecast

| Go | Rust |
| :--- | :--- |
| `Intermittent` | [`forecast::FittedCroston`] |
| `Croston` | [`forecast::Croston`] |
| `Intermittent.Forecast` | [`forecast::FittedCroston::forecast_into`] |
| `Sparse` | [`forecast::Croston::is_sparse`] |
| `Event` | [`forecast::Event`] |
| `Events` | [`forecast::event_columns`] |
| `Annual` | [`forecast::Event::annual`] |
| `Lebaran` | [`forecast::Event::lebaran`] |
| `Harbolnas` | [`forecast::Event::harbolnas`] |
| `Option` | [`forecast::GlobalForecaster`]; its methods, and those of the others |
| `Lags` | [`forecast::GlobalForecaster::lags`] |
| `Season` | [`forecast::GlobalForecaster::season`], [`forecast::HoltWinters::season`] |
| `Holdout` | [`forecast::GlobalForecaster::holdout`], [`forecast::HoltWinters::holdout`], [`forecast::Croston::holdout`] |
| `Inputs` | [`forecast::GlobalForecaster::fit`]; its argument |
| `Trees` | [`forecast::GlobalForecaster::booster`] |
| `Model` | [`forecast::FittedGlobalForecaster`] |
| `Model.Features` | [`forecast::FittedGlobalForecaster::n_inputs`] |
| `Fit` | [`forecast::GlobalForecaster::fit`] |
| `Model.Forecast` | [`forecast::FittedGlobalForecaster::forecast`] |
| `Model.ForecastWith` | [`forecast::FittedGlobalForecaster::forecast_into`] |
| `Model.Rows` | [`forecast::FittedGlobalForecaster::row`] |
| `Hierarchy` | [`forecast::Hierarchy`] |
| `Hierarchy.Leaves` | [`forecast::Hierarchy::leaves`] |
| `Hierarchy.Sum` | [`forecast::Hierarchy::sum`] |
| `Reconciliation` | [`forecast::Reconciliation`] |
| `Hierarchy.Reconcile` | [`forecast::Hierarchy::reconcile`] |
| `Model.Variance` | [`forecast::FittedGlobalForecaster::variance`] |
| `Smoothing` | [`forecast::FittedHoltWinters`] |
| `Smooth` | [`forecast::HoltWinters::fit`] |
| `Smoothing.Forecast` | [`forecast::FittedHoltWinters::forecast`] |

## io/mim

| Go | Rust |
| :--- | :--- |
| `ExportOptions` | [`tensor::Recorded::text`], [`model::Weights::text`]; what the file says of itself |
| `Export`, `ExportFunc` | [`tensor::Recorded::to_mim`] |
| `Model.ApplyLoRA` | [`model::Model::with_adapter`] |
| `Model.LoRA` | [`model::Model::adapter`] |
| `UnsupportedError` | [`StatError::Unsupported`] |
| `UnsupportedError.Error` | [`StatError`]; its `Display` |
| `UnsupportedError.Is` | [`StatError`]; `==` and `matches!` |
| `Dim` | [`model::Dim`] |
| `Dim.String`, `ValueInfo.String` | [`model::Dim`]; its `Debug` |
| `ValueInfo` | [`model::ValueInfo`] |
| `ValueInfo.DType` | [`model::ValueInfo::dtype`] |
| `Model` | [`model::Model`] |
| `Open` | [`model::Model::open`] |
| `Parse` | [`model::Model::from_map`] |
| `Model.SetMaxValueBytes` | [`model::Session::set_value_limit`] |
| `Model.Inputs` | [`model::Model::inputs`] |
| `Model.Outputs` | [`model::Model::outputs`] |
| `Model.Metadata` | [`model::Model::file`]; the file's `metadata` |
| `Model.Run`, `Session.Run` | [`model::Session::run`] |
| `Model.Close` | [`model::Model`]; dropping it |
| `Model.WriteWith` | [`llm::Pretrained::save`]; for other files, `mim::Writer` |
| `Session` | [`model::Session`] |
| `Model.NewSession` | [`model::Model::session`] |
| `Session.Reset` | [`model::Session::reset`] |
| `SaveOptions` | [`model::Weights::half`], [`model::Weights::quantize`], [`model::Weights::text`] |
| `Save` | [`model::Weights::params`] |
| `WriteTensors` | [`model::Weights::floats`] |
| `Model.Names` | [`model::Model::names`] |
| `Model.Tensor` | [`model::Model::tensor`] |
| `Model.Training` | [`model::Model::file`]; the file's `section` |
| `Model.Load` | [`model::Model::load`] |
| `Model.LoadPrefixed`, `Model.LoadOn`, `Model.LoadPrefixedOn` | [`model::Model::load`]; its argument tells each parameter's name, a tape is the processor's |

## io/parquet

| Go | Rust |
| :--- | :--- |
| `Type` | [`parquet::Type`] |
| `Type.String` | [`parquet::Type`]; its `Debug` |
| `Column` | [`parquet::Column`] |
| `File` | [`parquet::File`] |
| `Open` | [`parquet::File::open`] |
| `OpenFile` | [`parquet::File::from_bytes`] |
| `File.Close` | [`parquet::File`]; dropping it |
| `File.Rows` | [`parquet::File::rows`] |
| `File.RowGroups` | [`parquet::File::groups`] |
| `File.RowGroupRows` | [`parquet::File::group`] |
| `File.Columns` | [`parquet::File::columns`] |
| `File.Column` | [`parquet::File::column`] |
| `File.Metadata` | [`parquet::File::metadata`] |
| `File.CreatedBy` | [`parquet::File::created_by`] |
| `Reader`, `File.Reader` | [`parquet::File::numbers`], [`parquet::File::strings`] |
| `Reader.Reset` | [`parquet::Numbers::open`], [`parquet::Strings::open`] |
| `Reader.ReadFloat32`, `Reader.ReadFloat64`, `Reader.ReadInt32`, `Reader.ReadInt64` | [`parquet::Numbers::read`], [`parquet::Numbers::read_nulls`] |
| `Reader.ReadStrings`, `Reader.ReadBytes` | [`parquet::Strings::read`] |

## linear

| Go | Rust |
| :--- | :--- |
| `Regression` | [`ml::LinearRegression::fit`] |
| `Logistic` | [`ml::LogisticRegression::fit`] |
| `Model` | [`ml::FittedLinearRegression`], [`ml::FittedLogisticRegression`] |
| `Model.Weight` | [`ml::FittedLinearRegression::coefficients`], [`ml::FittedLogisticRegression::coefficients`] |
| `Model.Predict` | [`ml::FittedLinearRegression::predict`], [`ml::FittedLogisticRegression::predict_proba`] |
| `Option` | [`ml::LinearRegression`], [`ml::LogisticRegression`]; their methods |
| `L1` | [`ml::LinearRegression::l1`], [`ml::LogisticRegression::l1`] |
| `L2` | [`ml::LinearRegression::l2`], [`ml::LogisticRegression::l2`] |
| `MaxIter` | [`ml::LinearRegression::max_iter`], [`ml::LogisticRegression::max_iter`] |
| `Tolerance` | [`ml::LinearRegression::tol`], [`ml::LogisticRegression::tol`] |
| `Workers` | see "Threads" |
| `Classes` | [`ml::LogisticRegression::n_classes`] |
| `Merge` | [`ml::FittedLinearRegression::merge`], [`ml::FittedLogisticRegression::merge`] |
| `Module.Model`, `Shape`, `Module`, `NewModule`, `Model.Shape`, `Model.Module`, `Module.Shape` | [`ml::Export`], [`ml::Restore`] |
| `Module.Forward` | [`ml::TableModel::answers`] |

## llm

| Go | Rust |
| :--- | :--- |
| `LoRAConfig` | [`llm::LoraConfig`] |
| `Model.AddLoRA` | [`llm::Pretrained::add_lora`] |
| `Model.Adapters` | [`llm::Pretrained::adapters`] |
| `Model.WriteAdapter` | [`llm::Pretrained::save_adapter`] |
| `Model.ReadAdapter` | [`llm::Pretrained::load_adapter`] |
| `Model.MergeLoRA` | [`llm::Pretrained::merge_lora`] |
| `Model.Quantize` | [`llm::Pretrained::quantize`] |
| `Model.Tensors` | [`llm::Pretrained::file`], [`llm::Pretrained::save`] |
| `Config` | [`llm::LlmConfig`] |
| `Config.Local` | [`llm::LlmConfig::is_local`] |
| `Block` | [`nn::decoder::DecoderBlock`] |
| `Model` | [`llm::Pretrained`], [`llm::Llm`] |
| `Load` | [`llm::Pretrained::open`] |
| `Model.Params` | [`llm::Llm::params`] |
| `Model.NewCaches` | [`llm::Pretrained::start`] |
| `Model.Logits` | [`llm::Pretrained::feed_all`] |
| `Model.LogitsEmbeds` | [`llm::Pretrained::feed_vectors`] |
| `TeachOptions` | [`llm::Teaching`] |
| `Taught` | [`llm::Taught`] |
| `Teach` | [`llm::teach`] |
| `Model.Hidden` | [`llm::Pretrained::hidden`] |
| `Model.EmbedTokens` | [`llm::Pretrained::embed_tokens`] |
| `Model.HiddenEmbeds` | [`llm::Pretrained::hidden_vectors`] |
| `Model.SetPrecision` | [`llm::Pretrained::set_half`] |
| `Model.Loss` | [`llm::Llm::loss`], [`llm::Pretrained::backward`] |
| `Model.Score` | [`llm::Pretrained::score`] |
| `Model.Forward` | [`llm::Llm::logits`] |
| `Model.Head` | [`llm::Pretrained::head`] |
| `Model.Embedding` | [`llm::Pretrained::embedding`] |

## metrics

| Go | Rust |
| :--- | :--- |
| `Metric` | [`train::Metric`] |
| `Metric.Name` | [`train::Metric::name`] |
| `Metric.Update` | [`train::Metric::update`] |
| `Metric.Value` | [`train::Metric::value`] |
| `Accuracy` | [`metrics::accuracy`], [`train::Accuracy`] |
| `ClassAccuracy` | [`metrics::accuracy`]; of the classes a model predicts |
| `Confusion` | [`metrics::confusion_matrix`] |
| `PerClass` | [`metrics::class_score`] |
| `Precision` | [`metrics::precision`] |
| `Recall` | [`metrics::recall`] |
| `F1` | [`metrics::f1`] |
| `LogLoss` | [`metrics::log_loss`] |
| `ROCAUC` | [`metrics::roc_auc`] |
| `MAE` | [`metrics::mae`] |
| `RMSE` | [`metrics::rmse`] |
| `R2` | [`metrics::r2`] |

## mimir

| Go | Rust |
| :--- | :--- |
| `Device` | [`engine::Device`] |
| `Auto` | [`engine::gpus`]; its first, or `Device::Cpu` if there is none |
| `Devices` | [`engine::devices`] |
| `CPU` | [`engine::Device::Cpu`] |
| `GPU` | [`engine::gpus`]; its first |

## neighbors

| Go | Rust |
| :--- | :--- |
| `Shape`, `Module`, `NewModule`, `Model.Shape`, `Model.Module`, `Module.Shape` | [`ml::Export`], [`ml::Restore`] |
| `Module.Forward` | [`ml::TableModel::answers`] |
| `Model` | [`ml::FittedKnnClassifier`], [`ml::FittedKnnRegressor`] |
| `Option` | [`ml::KnnClassifier`], [`ml::KnnRegressor`]; their methods |
| `K` | [`ml::KnnClassifier::k`], [`ml::KnnRegressor::k`] |
| `ByDistance` | [`ml::Weights::Distance`] |
| `Metric` | [`ml::Distance`] |
| `Raw` | [`ml::KnnClassifier`]; the features as they are, unless a `preprocessing::StandardScaler` comes before |
| `Classes` | [`ml::KnnClassifier::n_classes`] |
| `Fit` | [`ml::KnnClassifier::fit`], [`ml::KnnRegressor::fit`] |
| `Neighbor`, `Model.Neighbors` | [`ml::FittedKnnClassifier::kneighbors`] |
| `Model.Predict` | [`ml::FittedKnnClassifier::predict_proba`], [`ml::FittedKnnRegressor::predict`] |

## nn

| Go | Rust |
| :--- | :--- |
| `Checkpoint` | [`tensor::Tape::checkpoint`] |
| `Conv1d`, `NewConv1d` | [`nn::layers::Conv1dLayer`] |
| `Conv1d.Forward` | [`nn::layers::Conv1dLayer::forward`] |
| `Conv3d`, `NewConv3d` | [`nn::layers::Conv3dLayer`] |
| `Conv3d.Forward` | [`nn::layers::Conv3dLayer::forward`] |
| `NewDepthwiseConv2d` | [`tensor::Conv2d::groups`] |
| `ConvTranspose2d`, `NewConvTranspose2d` | [`nn::ConvTranspose2dLayer`] |
| `ConvTranspose2d.Forward` | [`nn::ConvTranspose2dLayer::forward`] |
| `ConvTranspose1d`, `NewConvTranspose1d` | [`nn::layers::ConvTranspose1dLayer`] |
| `ConvTranspose1d.Forward` | [`nn::layers::ConvTranspose1dLayer::forward`] |
| `GroupNorm`, `NewGroupNorm` | [`nn::layers::GroupNorm`] |
| `GroupNorm.Forward` | [`nn::layers::GroupNorm::forward`] |
| `GlobalAvgPool` | [`nn::Activation::GlobalAvgPool`] |
| `Upsample` | [`nn::layers::Upsample`] |
| `Cast` | [`llm::Pretrained::set_half`], [`engine::Engine::cast`]; a tape trains whole `f32`s or `f64`s, and its precision is a type: `Tape<f32>` |
| `Graph`, `NewGraph`, `GraphFromEdgeIndex` | [`nn::layers::Graph`] |
| `Graph.Nodes` | [`nn::layers::Graph::nodes`] |
| `Graph.Edges` | [`nn::layers::Graph::edges`] |
| `Graph.WithSelfLoops` | [`nn::layers::Graph::with_self_loops`] |
| `Graph.Adjacency` | [`nn::layers::Graph::adjacency`] |
| `Graph.Source` | [`nn::layers::Graph::sources`] |
| `Graph.Target` | [`nn::layers::Graph::targets`] |
| `Graph.Sum` | [`nn::layers::Graph::sum`] |
| `Graph.Mean` | [`nn::layers::Graph::mean`] |
| `Graph.Max` | [`nn::layers::Graph::max`] |
| `Graph.Softmax` | [`nn::layers::Graph::softmax`] |
| `GCNConv`, `NewGCNConv` | [`nn::layers::GcnConv`] |
| `GCNConv.Convolve` | [`nn::layers::GcnConv::convolve`] |
| `SAGEConv`, `NewSAGEConv` | [`nn::layers::SageConv`] |
| `SAGEConv.Convolve` | [`nn::layers::SageConv::convolve`] |
| `GATConv`, `NewGATConv` | [`nn::layers::GatConv`] |
| `GATConv.Convolve` | [`nn::layers::GatConv::convolve`] |
| `Linear`, `NewLinear` | [`nn::Linear`] |
| `Linear.Forward` | [`nn::Linear::forward`] |
| `Conv2d`, `NewConv2d` | [`nn::Conv2dLayer`] |
| `Conv2d.Forward` | [`nn::Conv2dLayer::forward`] |
| `Embedding`, `NewEmbedding` | [`nn::Embedding`] |
| `Embedding.Forward` | [`nn::Embedding::lookup`] |
| `LayerNorm`, `NewLayerNorm` | [`nn::LayerNorm`] |
| `LayerNorm.Forward` | [`nn::LayerNorm::forward`] |
| `BatchNorm` | [`nn::BatchNorm`] |
| `NewBatchNorm1d` | [`nn::BatchNorm::new_1d`] |
| `NewBatchNorm2d` | [`nn::BatchNorm::new_2d`] |
| `BatchNorm.SetTraining` | [`nn::BatchNorm::set_training`] |
| `BatchNorm.Forward` | [`nn::BatchNorm::forward`] |
| `Dropout`, `NewDropout` | [`nn::Dropout`] |
| `Dropout.SetTraining` | [`nn::Dropout::set_training`] |
| `Dropout.Forward` | [`nn::Dropout::forward`] |
| `Sequential`, `NewSequential` | [`nn::Sequential`] |
| `Sequential.Forward` | [`nn::Sequential::forward`] |
| `ReLU` | [`nn::Activation::Relu`] |
| `GELU` | [`nn::Activation::Gelu`] |
| `Sigmoid` | [`nn::Activation::Sigmoid`] |
| `Tanh` | [`nn::Activation::Tanh`] |
| `SiLU` | [`nn::Activation::Silu`] |
| `Softmax` | [`nn::Activation::Softmax`] |
| `LogSoftmax` | [`nn::Activation::LogSoftmax`] |
| `Flatten` | [`nn::Activation::Flatten`] |
| `MaxPool2d` | [`nn::Activation::MaxPool`] |
| `AvgPool2d` | [`nn::Activation::AvgPool`] |
| `LoRA`, `NewLoRA` | [`nn::layers::Lora`] |
| `LoRA.Forward` | [`nn::layers::Lora::forward`] |
| `Module` | [`nn::Module`] |
| `Module.Forward` | [`nn::Module::forward`] |
| `Func`, `Func.Forward` | [`nn::Module::forward`]; a type of one's own with this method |
| `Parameters`, `NamedParams`, `AllParams` | [`nn::Module::params`]; the layers' fields are public, and what trains or not is `tensor::Tape::set_trainable` |
| `To` | [`train::Trainer::replicas`]; a network trains on a GPU by `engine::Mesh` or the models that take a `engine::Device` |
| `Train`, `Eval` | [`nn::Module::set_training`] |
| `BatchNorms` | [`nn::Module::states`] |
| `ManualSeed` | [`random::Rng::seed_from_u64`]; layers take the generator |
| `Option` | [`nn::Linear`]; the layers' own methods and fields |
| `NoBias` | [`nn::Linear::with_bias`] |
| `Stride` | [`tensor::Conv1d::stride`], [`tensor::Conv2d::stride`], [`tensor::Conv3d::stride`] |
| `Padding` | [`tensor::Conv1d::padding`], [`tensor::Conv2d::padding`], [`tensor::Conv3d::padding`] |
| `Dilation` | [`tensor::Conv1d::dilation`], [`tensor::Conv2d::dilation`], [`tensor::Conv3d::dilation`] |
| `Groups` | [`tensor::Conv1d::groups`], [`tensor::Conv2d::groups`], [`tensor::Conv3d::groups`] |
| `Eps` | [`nn::LayerNorm::eps`], [`nn::RmsNorm::eps`], [`nn::BatchNorm::eps`] |
| `Momentum` | [`nn::BatchNorm::set_momentum`] |
| `Seed` | [`nn::Dropout::seeded`] |
| `NegativeSlope` | [`nn::layers::GatConv::slope`] |
| `MeanHeads` | [`nn::layers::GatConv::new`]; its argument `concat` |
| `QuantizeWeight` | [`tensor::quant::QMatrix::quantize`] |
| `Quantize` | [`llm::Pretrained::quantize`], [`nn::layers::QuantizedLinear`] |
| `Replicate` | [`train::Replica`] |
| `Inference` | [`tensor::Recorded::to_mim`], [`nn::Module::set_training`]; a saved graph shares its weights among sessions |
| `NumLayers` | [`nn::rnn::RecurrentSpec::layers`] |
| `Bidirectional` | [`nn::rnn::RecurrentSpec::bidirectional`] |
| `BatchFirst` | [`nn::rnn::Recurrent::forward`]; sequences are `[batch, time, features]` |
| `LayerDropout` | [`nn::rnn::Recurrent::with_layer_dropout`] |
| `RNNReLU` | [`nn::rnn::Cell::RnnRelu`] |
| `StepCheckpoint` | [`nn::rnn::Recurrent::with_step_checkpoint`] |
| `RNN`, `NewRNN` | [`nn::rnn::Recurrent::rnn`] |
| `LSTM`, `NewLSTM` | [`nn::rnn::Recurrent::lstm`] |
| `GRU`, `NewGRU` | [`nn::rnn::Recurrent::gru`] |
| `RNN.Forward`, `LSTM.Forward`, `GRU.Forward` | [`nn::rnn::Recurrent::forward`] |
| `RNN.Run`, `LSTM.Run`, `GRU.Run` | [`nn::rnn::Recurrent::forward_from`], [`nn::rnn::Recurrent::forward_full`] |
| `ShardRule`, `Shard`, `Rules` | [`train::Layouts::put`] |
| `FullyShard` | [`train::Layouts::fully_sharded`] |
| `TensorParallel` | [`train::Layouts::tensor_parallel`] |
| `RMSNorm`, `NewRMSNorm` | [`nn::RmsNorm`] |
| `RMSNorm.Forward` | [`nn::RmsNorm::forward`] |
| `RotaryEmbedding`, `NewRotaryEmbedding` | [`nn::decoder::RotaryEmbedding`] |
| `LinearRoPEScaling` | [`nn::decoder::RopeScaling::Linear`] |
| `Llama3RoPEScaling` | [`nn::decoder::RopeScaling::Llama3`] |
| `RotaryEmbedding.Turn`, `RotaryEmbedding.Rotate`, `RotaryEmbedding.Apply` | [`nn::decoder::RotaryEmbedding::rotate`] |
| `MultiheadAttention`, `NewMultiheadAttention` | [`nn::attention::MultiheadAttention`] |
| `MultiheadAttention.Forward` | [`nn::attention::MultiheadAttention::forward`] |
| `MultiheadAttention.Attend` | [`nn::attention::MultiheadAttention::attend`] |
| `KVCache`, `NewKVCache` | [`nn::decoder::KvCache`] |
| `KVCache.Len` | [`nn::decoder::KvCache::len`] |
| `KVCache.Cap` | [`nn::decoder::KvCache::capacity`] |
| `KVCache.Reset` | [`nn::decoder::KvCache::clear`] |
| `KVCache.Truncate` | [`nn::decoder::KvCache::truncate`] |
| `KVCache.Append`, `KVCache.Buffers`, `KVCache.Positions`, `KVCache.Write`, `KVCache.Advance` | [`nn::decoder::DecoderBlock::step`]; the block writes its keys and values there itself |
| `SelfAttention`, `NewSelfAttention` | [`nn::decoder::SelfAttention`] |
| `SelfAttention.Forward` | [`nn::decoder::SelfAttention::forward`] |
| `SelfAttention.Decode` | [`nn::decoder::SelfAttention::attend`], [`nn::decoder::DecoderBlock::step`] |
| `MLP`, `NewMLP` | [`nn::decoder::Mlp`] |
| `MLP.Forward` | [`nn::decoder::Mlp::forward`] |
| `GatedMLP`, `NewGatedMLP` | [`nn::decoder::GatedMlp`] |
| `GatedMLP.Forward` | [`nn::decoder::GatedMlp::forward`] |
| `DecoderBlock` | [`nn::decoder::DecoderBlock`] |
| `NewGPT2Block` | [`nn::decoder::DecoderBlock::gpt2`] |
| `NewLlamaBlock` | [`nn::decoder::DecoderBlock::llama`] |
| `DecoderBlock.Forward` | [`nn::decoder::DecoderBlock::forward`] |
| `DecoderBlock.Decode` | [`nn::decoder::DecoderBlock::step`] |
| `TransformerEncoderLayer`, `NewTransformerEncoderLayer` | [`nn::attention::TransformerBlock`] |
| `TransformerEncoderLayer.Forward` | [`nn::attention::TransformerBlock::forward`] |
| `TransformerEncoderLayer.Encode` | [`nn::attention::TransformerBlock::forward_masked`] |

## nn/loss

| Go | Rust |
| :--- | :--- |
| `Func` | [`train::LossFn`] |
| `CrossEntropy` | [`nn::loss::cross_entropy`] |
| `NLL` | [`nn::loss::nll`] |
| `BCEWithLogits` | [`nn::loss::bce_with_logits`] |
| `MSE` | [`nn::loss::mse`] |
| `L1` | [`nn::loss::l1`] |
| `Huber` | [`nn::loss::huber`] |
| `LabelSmoothing` | [`nn::loss::cross_entropy`]; its argument |
| `Focal` | [`nn::loss::focal_classes`] |
| `BinaryFocal` | [`nn::loss::focal`] |
| `BCE` | [`nn::loss::bce`] |
| `KLDiv` | [`nn::loss::kl_div`] |
| `SmoothL1` | [`nn::loss::smooth_l1`] |
| `Hinge` | [`nn::loss::hinge`] |
| `MarginRanking` | [`nn::loss::margin_ranking`] |
| `Triplet` | [`nn::loss::triplet`] |
| `CosineEmbedding` | [`nn::loss::cosine_embedding`] |
| `PoissonNLL` | [`nn::loss::poisson_nll`] |
| `GaussianNLL` | [`nn::loss::gaussian_nll`] |
| `Dice` | [`nn::loss::dice_classes`] |
| `BinaryDice` | [`nn::loss::dice_with_logits`], [`nn::loss::dice`] |

## optim

| Go | Rust |
| :--- | :--- |
| `State` | [`nn::optim::OptimizerState`] |
| `Rule` | [`nn::optim::Optimizer`]; for a rule of one's own, `tensor::Tape::param_mut` gives a parameter and its gradient |
| `Optimizer`, `New` | [`nn::optim::Optimizer`] |
| `Optimizer.Params` | [`nn::Module::params`]; `step` takes them |
| `Optimizer.Over` | [`nn::optim::Optimizer::fresh`] |
| `Optimizer.LR`, `LR` | [`nn::optim::Optimizer::lr`] |
| `Optimizer.SetLR` | [`nn::optim::Optimizer::set_lr`] |
| `Optimizer.GradScale` | [`nn::optim::Optimizer::grad_scale`] |
| `Optimizer.SetGradScale` | [`nn::optim::Optimizer::set_grad_scale`] |
| `Optimizer.ClipNorm`, `Optimizer.SetClipNorm`, `ClipNorm` | [`nn::optim::Optimizer::clip_grad_norm`] |
| `Optimizer.GradsFinite` | [`nn::optim::Optimizer::grads_finite`] |
| `Optimizer.Steps` | [`nn::optim::Optimizer::steps`] |
| `Optimizer.ZeroGrad` | [`tensor::Tape::zero_grad`] |
| `Optimizer.Step` | [`nn::optim::Optimizer::step`] |
| `Optimizer.Snapshot` | [`nn::optim::Optimizer::snapshot`] |
| `Optimizer.Restore` | [`nn::optim::Optimizer::restore`] |
| `Option` | [`nn::optim::Optimizer`]; its methods |
| `Momentum` | [`nn::optim::Optimizer::momentum`] |
| `Dampening` | [`nn::optim::Optimizer::dampening`] |
| `Nesterov` | [`nn::optim::Optimizer::nesterov`] |
| `WeightDecay` | [`nn::optim::Optimizer::weight_decay`] |
| `Betas` | [`nn::optim::Optimizer::betas`] |
| `Eps` | [`nn::optim::Optimizer::eps`] |
| `Alpha`, `Rho` | [`nn::optim::Optimizer::betas`]; its second number |
| `LRDecay` | [`nn::optim::Optimizer::lr_decay`] |
| `InitialAccumulator` | [`nn::optim::Optimizer::initial_accumulator`] |
| `MomentumDecay` | [`nn::optim::Optimizer::momentum_decay`] |
| `MasterWeights` | [`nn::optim::Optimizer::step`]; parameters are always whole, so none are kept beside them |
| `SGD` | [`nn::optim::Optimizer::sgd`] |
| `Adam` | [`nn::optim::Optimizer::adam`] |
| `AdamW` | [`nn::optim::Optimizer::adamw`] |
| `RMSprop` | [`nn::optim::Optimizer::rmsprop`] |
| `Adagrad` | [`nn::optim::Optimizer::adagrad`] |
| `Adadelta` | [`nn::optim::Optimizer::adadelta`] |
| `Adamax` | [`nn::optim::Optimizer::adamax`] |
| `NAdam` | [`nn::optim::Optimizer::nadam`] |
| `RAdam` | [`nn::optim::Optimizer::radam`] |
| `Lion` | [`nn::optim::Optimizer::lion`] |
| `Schedule` | [`train::Trainer::schedule`]; its argument |
| `StepDecay` | [`nn::optim::schedule::step_decay`] |
| `Cosine` | [`nn::optim::schedule::cosine`] |
| `Warmup` | [`nn::optim::schedule::warmup`] |
| `Exponential` | [`nn::optim::schedule::exponential`] |
| `Polynomial` | [`nn::optim::schedule::polynomial`] |
| `OneCycle` | [`nn::optim::schedule::one_cycle`] |

## recommend

| Go | Rust |
| :--- | :--- |
| `Shape`, `Module`, `NewModule`, `Model.Shape`, `Model.Module`, `Module.Shape` | [`recommend::FittedAls::restore`], [`recommend::FittedAls::open_mim`], [`ml::Export`] |
| `Module.Forward`, `Model.Score` | [`recommend::FittedAls::score`] |
| `Event` | [`recommend::Als::fit`]; a user, an item and a number |
| `Option` | [`recommend::Als`]; its methods |
| `Factors` | [`recommend::Als::new`] |
| `Iterations` | [`recommend::Als::iterations`] |
| `L2` | [`recommend::Als::l2`] |
| `Alpha` | [`recommend::Als::alpha`] |
| `Ratings` | [`recommend::Als::ratings`] |
| `Seed` | [`random::Rng::seed_from_u64`]; `fit` takes the generator |
| `Workers` | see "Threads" |
| `Model` | [`recommend::FittedAls`] |
| `Fit` | [`recommend::Als::fit`] |
| `Model.Recommend` | [`recommend::FittedAls::recommend`] |
| `Model.Similar` | [`recommend::FittedAls::similar`] |
| `Model.HitRate` | [`recommend::FittedAls::hit_rate`] |

## rl

| Go | Rust |
| :--- | :--- |
| `DQNConfig` | [`rl::DqnConfig`] |
| `DQN` | [`rl::Dqn`] |
| `DQN.Act` | [`rl::Dqn::act`] |
| `DQN.Values` | [`rl::Dqn::values_into`] |
| `TrainDQN` | [`rl::train_dqn`] |
| `Episode` | [`rl::Episode`] |
| `Episode.Steps` | [`rl::Episode::steps`] |
| `Log` | [`rl::Log`] |
| `Log.Steps` | [`rl::Log::steps`] |
| `Log.Split` | [`rl::Log::split`] |
| `Record` | [`rl::record`] |
| `OfflineConfig` | [`rl::OfflineConfig`] |
| `QShape`, `NewQ`, `Q.Shape` | [`rl::Q::restore`], [`rl::Q::open_mim`] |
| `Q` | [`rl::Q`] |
| `Q.Forward`, `Q.ValuesOf` | [`rl::Q::values_into`] |
| `Q.Act` | [`rl::Q::act`] |
| `FittedQ` | [`rl::fitted_q`] |
| `Estimate` | [`rl::Estimate`] |
| `Q.Estimate` | [`rl::Q::estimate`] |
| `PPOConfig` | [`rl::PpoConfig`] |
| `PPO`, `NewPPO` | [`rl::Ppo`] |
| `PPO.Act` | [`rl::Ppo::act`] |
| `PPO.Probabilities` | [`rl::Ppo::probabilities_into`] |
| `TrainPPO` | [`rl::train_ppo`] |
| `PPO.Train` | [`rl::Ppo::train`] |
| `Step` | [`rl::Step`] |
| `Env` | [`rl::Env`] |
| `Env.Observation` | [`rl::Env::observation`] |
| `Env.Actions` | [`rl::Env::actions`] |
| `Env.Reset` | [`rl::Env::reset`] |
| `Env.Step` | [`rl::Env::step`] |
| `Policy` | [`rl::Policy`] |
| `Policy.Act` | [`rl::Policy::act`] |
| `Evaluate` | [`rl::evaluate`] |
| `CartPole`, `NewCartPole` | [`rl::CartPole`] |
| `CartPole.Observation` | [`rl::CartPole::observation`] |
| `CartPole.Actions` | [`rl::CartPole::actions`] |
| `CartPole.Reset` | [`rl::CartPole::reset`] |
| `CartPole.Step` | [`rl::CartPole::step`] |
| `Chain` | [`rl::Chain`] |
| `Chain.Observation` | [`rl::Chain::observation`] |
| `Chain.Actions` | [`rl::Chain::actions`] |
| `Chain.Reset` | [`rl::Chain::reset`] |
| `Chain.Step` | [`rl::Chain::step`] |

## rules

| Go | Rust |
| :--- | :--- |
| `Rule` | [`rules::Rule`] |
| `Option` | [`rules::Apriori`]; its methods |
| `MinSupport` | [`rules::Apriori::min_support`] |
| `MinConfidence` | [`rules::Apriori::min_confidence`] |
| `MaxItems` | [`rules::Apriori::max_len`] |
| `Top` | [`rules::Apriori::top`] |
| `Mine` | [`rules::Apriori::fit`] |

## survival

| Go | Rust |
| :--- | :--- |
| `Option` | [`survival::CoxPh`], [`survival::RandomSurvivalForest`]; their methods |
| `L2` | [`survival::CoxPh::l2`] |
| `Iterations` | [`survival::CoxPh::max_iter`] |
| `Trees` | [`survival::RandomSurvivalForest::new`] |
| `MinLeaf` | [`survival::RandomSurvivalForest::min_leaf`] |
| `MaxDepth` | [`survival::RandomSurvivalForest::max_depth`] |
| `PerNode` | [`survival::RandomSurvivalForest::max_features`] |
| `Splits` | [`survival::RandomSurvivalForest::n_splits`] |
| `Seed` | [`random::Rng::seed_from_u64`]; `fit` takes the generator |
| `Workers` | see "Threads" |
| `Proportional` | [`survival::FittedCoxPh`] |
| `Cox` | [`survival::CoxPh::fit`] |
| `Proportional.Risk`, `Model.Risk` | [`survival::FittedCoxPh::predict`] |
| `Proportional.EventTimes` | [`survival::FittedCoxPh::event_times`] |
| `Proportional.Survival`, `Model.Survival` | [`survival::FittedCoxPh::survival_function_into`] |
| `RandomForest` | [`survival::FittedRandomSurvivalForest`] |
| `SurvivalTree` | [`survival::SurvivalTree`] |
| `Node` | [`survival::SurvivalNode`] |
| `Leaf` | [`survival::SurvivalNode::Leaf`] |
| `Forest` | [`survival::RandomSurvivalForest::fit`] |
| `RandomForest.EventTimes` | [`survival::FittedRandomSurvivalForest::event_times`] |
| `RandomForest.Hazard` | [`survival::FittedRandomSurvivalForest::cumulative_hazard_into`] |
| `RandomForest.Survival` | [`survival::FittedRandomSurvivalForest::survival_function_into`] |
| `RandomForest.Risk` | [`survival::FittedRandomSurvivalForest::predict`] |
| `Data` | [`survival::CoxPh::fit`]; its arguments |
| `Data.Rows` | [`linalg::Matrix::rows`] |
| `Curve` | [`survival::FittedKaplanMeier`] |
| `Curve.At` | [`survival::FittedKaplanMeier::survival_at`] |
| `Curve.Median` | [`survival::FittedKaplanMeier::median`] |
| `KaplanMeier` | [`survival::KaplanMeier::fit`] |
| `Concordance`, `Score` | [`survival::concordance_index`] |
| `Model`, `Model.EventTimes` | [`survival::FittedCoxPh::event_times`], [`survival::FittedRandomSurvivalForest::event_times`] |
| `Median` | [`survival::FittedCoxPh::median_one`], [`survival::FittedKaplanMeier::median`] |
| `SurvivalAt` | [`survival::FittedCoxPh::survival_at`] |

## svm

| Go | Rust |
| :--- | :--- |
| `Shape`, `Module`, `NewModule`, `Model.Shape`, `Model.Module`, `Module.Shape` | [`ml::Export`], [`ml::Restore`] |
| `Module.Forward` | [`ml::TableModel::answers`] |
| `Model` | [`ml::FittedSvc`], [`ml::FittedSvr`] |
| `Model.SupportVectors` | [`ml::FittedSvc::support_vectors`], [`ml::FittedSvr::support_vectors`] |
| `Option` | [`ml::Svc`], [`ml::Svr`]; their methods |
| `C` | [`ml::Svc::c`], [`ml::Svr::c`] |
| `Kernel` | [`ml::Kernel`] |
| `Gamma` | [`ml::Gamma`] |
| `Coef0`, `Degree` | [`ml::Kernel::Poly`] |
| `Epsilon` | [`ml::Svr::epsilon`] |
| `Tol` | [`ml::Svc::tol`], [`ml::Svr::tol`] |
| `MaxIter` | [`ml::Svc::max_iter`], [`ml::Svr::max_iter`] |
| `Classes` | [`ml::Svc::n_classes`] |
| `Workers` | see "Threads" |
| `CacheMB` | [`ml::Svc::cache_size`], [`ml::Svr::cache_size`] |
| `Fit` | [`ml::Svc::fit`], [`ml::Svr::fit`] |
| `Model.Decision` | [`ml::FittedSvc::decision_function_one`] |
| `Model.Predict` | [`ml::FittedSvc::predict`] |

## tabular

| Go | Rust |
| :--- | :--- |
| `Scaler` | [`preprocessing::FittedStandardScaler`] |
| `FitScaler` | [`preprocessing::StandardScaler::fit_present`] |
| `Scaler.Transform` | [`preprocessing::FittedStandardScaler::transform`] |
| `Task` | [`ml::Answers`] |
| `Task.String` | [`ml::Answers`]; its `Debug` |
| `Data` | [`linalg::Matrix`]; the rows, with the answers in a slice |
| `Data.Rows` | [`linalg::Matrix::rows`] |
| `Data.Row` | [`linalg::Matrix::row`] |
| `Data.Check` | [`StatError`]; every `fit` checks its table |
| `Data.Classes` | [`data::Table::classes`] |
| `Data.Take` | [`preprocessing::take_rows`] |
| `Data.Split` | [`preprocessing::train_test_split`] |
| `Model` | [`ml::Predict`], [`ml::PredictProba`] |
| `Model.Predict` | [`ml::Predict::predict`] |
| `Fit` | [`preprocessing::cross_validate`]; its argument, a function that fits |
| `Score` | [`metrics::r2`], [`metrics::roc_auc`], [`metrics::log_loss`] |
| `CrossValidate` | [`preprocessing::cross_validate`] |

## tensor

| Go | Rust |
| :--- | :--- |
| `AttentionOption` | [`nn::attention::DotProduct`], [`engine::Attention`] |
| `Causal`, `CausalOffset` | [`nn::attention::DotProduct::causal`], [`engine::Attention::causal`] |
| `AdditiveMask` | [`nn::attention::DotProduct::add_mask`] |
| `BoolMask` | [`nn::attention::DotProduct::keep_mask`] |
| `AttentionScale` | [`nn::attention::DotProduct::scale`] |
| `ScaledDotProductAttention` | [`nn::attention::DotProduct::attend`], [`engine::Engine::attention`] |
| `Tensor.Detach` | [`tensor::Tape::detach`] |
| `Tensor.RequiresGrad` | [`tensor::Tape::requires_grad`] |
| `Tensor.Tracked`, `Param.Trainable` | [`tensor::Tape::is_trainable`] |
| `Tensor.Grad`, `Param.Grad` | [`tensor::Tape::grad`] |
| `Tensor.ZeroGrad`, `Param.ZeroGrad` | [`tensor::Tape::zero_grad`] |
| `Tensor.Backward` | [`tensor::Tape::backward`] |
| `Tensor.WithEffects` | [`nn::Module::states`], [`train::Trainer::precise_batch_norm`]; layers change their running numbers as they run |
| `Func`, `Func.Apply` | [`tensor::Tape::with_gradient`] |
| `Param`, `NewParam` | [`tensor::Tape::param`] |
| `Param.Frozen` | [`tensor::Tape::set_trainable`], [`tensor::Tape::detach`] |
| `NewBuffer` | [`tensor::Tape::leaf`] |
| `Param.Value` | [`tensor::Tape::value`] |
| `Param.Set` | [`tensor::Tape::param_mut`] |
| `Param.To`, `Param.Shard` | [`train::Sharded::give_back`], [`engine::Mesh::shard`]; `Sharded` takes a tape's parameters to its devices and gives them back |
| `FromBytes` | [`tensor::quant::QMatrix::from_bytes`], [`engine::Engine::data_as`] |
| `FromBytesFunc` | [`engine::Engine::mapped`] |
| `Tensor.Bytes`, `Tensor.ReadBytes` | [`tensor::Tensor::data`], [`engine::Engine::read_floats`], [`tensor::quant::QMatrix::as_bytes`] |
| `Checkpoint` | [`tensor::Tape::checkpoint`] |
| `ConvOptions` | [`tensor::Conv2d`] |
| `Tensor.Conv2d` | [`tensor::Tape::conv2d`] |
| `Tensor.MaxPool2d` | [`tensor::Tape::max_pool2d`] |
| `Tensor.AvgPool2d` | [`tensor::Tape::avg_pool2d`] |
| `Tensor.Conv1d` | [`tensor::Tape::conv1d`] |
| `Tensor.Conv3d` | [`tensor::Tape::conv3d`] |
| `Tensor.ConvTranspose1d` | [`tensor::Tape::conv_transpose1d`] |
| `Tensor.ConvTranspose2d` | [`tensor::Tape::conv_transpose2d`] |
| `Device` | [`engine::Device`] |
| `CPU` | [`engine::Device::Cpu`] |
| `GPU` | [`engine::gpus`]; its first |
| `Auto` | [`engine::gpus`]; its first, or `Device::Cpu` if there is none |
| `Devices` | [`engine::devices`] |
| `Device.Name`, `Device.String` | [`engine::Device`]; its `Debug` |
| `Device.Equal` | [`engine::Device`]; `==` |
| `DefaultDevice` | [`engine::default_device`] |
| `SetDefaultDevice` | [`engine::set_default_device`] |
| `SetMemoryBudget` | [`tensor::Tape::set_memory_budget`], [`engine::Engine::set_memory_limit`] |
| `MemoryBudget` | [`tensor::Tape::memory_budget`] |
| `Tensor.Device` | [`engine::Engine::device`] |
| `Tensor.To` | [`engine::Engine::data`]; a tensor is where its engine is, `engine::Group::broadcast` copies one to others |
| `Tensor.Add` | [`tensor::Tape::add`] |
| `Tensor.Sub` | [`tensor::Tape::sub`] |
| `Tensor.Mul` | [`tensor::Tape::mul`] |
| `Tensor.Div` | [`tensor::Tape::div`] |
| `Tensor.Maximum` | [`tensor::Tape::maximum`] |
| `Tensor.Minimum` | [`tensor::Tape::minimum`] |
| `Tensor.Less` | [`tensor::Tape::less`] |
| `Tensor.Greater` | [`tensor::Tape::greater`] |
| `Tensor.Equal` | [`tensor::Tape::equal`] |
| `Tensor.Fmod` | [`tensor::Tape::fmod`] |
| `Where` | [`tensor::Tape::where_`] |
| `Tensor.Cast` | [`tensor::Tensor::cast`], [`engine::Engine::cast`] |
| `Tensor.Clone` | [`tensor::Tensor::clone`] |
| `Tensor.Neg` | [`tensor::Tape::neg`] |
| `Tensor.Exp2` | [`tensor::Tape::exp2`] |
| `Tensor.Log2` | [`tensor::Tape::log2`] |
| `Tensor.Sin` | [`tensor::Tape::sin`] |
| `Tensor.Sqrt` | [`tensor::Tape::sqrt`] |
| `Tensor.Recip` | [`tensor::Tape::recip`] |
| `Tensor.Exp` | [`tensor::Tape::exp`] |
| `Tensor.Log` | [`tensor::Tape::ln`] |
| `Tensor.Cos` | [`tensor::Tape::cos`] |
| `Tensor.Abs` | [`tensor::Tape::abs`] |
| `Tensor.ReLU` | [`tensor::Tape::relu`] |
| `Tensor.Sigmoid` | [`tensor::Tape::sigmoid`] |
| `Tensor.Tanh` | [`tensor::Tape::tanh`] |
| `Tensor.GELU` | [`tensor::Tape::gelu`] |
| `Tensor.SiLU` | [`tensor::Tape::silu`] |
| `Tensor.FFT` | [`tensor::Tape::fft`] |
| `Tensor.IFFT` | [`tensor::Tape::ifft`] |
| `Tensor.RFFT` | [`tensor::Tape::rfft`] |
| `Tensor.IRFFT` | [`tensor::Tape::irfft`] |
| `ReduceOp` | [`engine::Reduction`] |
| `CPUs` | [`engine::Device::Cpu`]; as often as there should be devices |
| `GPUs` | [`engine::gpus`] |
| `Group`, `NewGroup` | [`engine::Group`] |
| `Group.Devices` | [`engine::Group::devices`] |
| `Group.Close` | [`engine::Group`]; dropping it |
| `Group.AllReduce`, `Group.AllReduceGrads` | [`engine::Group::all_reduce`] |
| `Group.Broadcast`, `Group.BroadcastParams` | [`engine::Group::broadcast`] |
| `Group.AllGather` | [`engine::Group::all_gather`] |
| `Group.ReduceScatter` | [`engine::Group::reduce_scatter`] |
| `Group.ReduceGrads` | [`engine::Group::reduce`] |
| `Tensor.Cholesky` | [`tensor::Tape::cholesky`] |
| `TriangularSolve` | [`tensor::Tape::triangular_solve`] |
| `Solve` | [`tensor::Tape::solve`] |
| `Tensor.Inv` | [`tensor::Tape::inv`] |
| `Tensor.Det` | [`tensor::Tape::det`] |
| `Tensor.SlogDet` | [`tensor::Tape::slogdet`] |
| `Tensor.QR` | [`tensor::Tape::qr`] |
| `Tensor.SVD` | [`tensor::Tape::svd`] |
| `Tensor.Eigh` | [`tensor::Tape::eigh`] |
| `ScanStep` | [`tensor::ScanFn`] |
| `ScanOption`, `ScanCheckpoint` | [`tensor::Tape::scan_every`] |
| `ScanReverse` | [`tensor::Tape::scan`]; its argument |
| `Scan` | [`tensor::Tape::scan`] |
| `Mesh`, `NewMesh` | [`engine::Mesh`] |
| `Traffic` | [`engine::Traffic`] |
| `Mesh.Traffic` | [`engine::Mesh::traffic`] |
| `Mesh.Shape` | [`engine::Mesh::shape`] |
| `Mesh.Axes` | [`engine::Mesh::axes`] |
| `Mesh.Devices`, `Mesh.Size` | [`engine::Mesh::size`] |
| `Mesh.Device` | [`engine::Mesh::on`] |
| `Mesh.String` | [`engine::Mesh`]; its `Debug` |
| `Mesh.Close` | [`engine::Mesh`]; dropping it |
| `Split`, `Tensor.Split` | [`tensor::Tape::split`] |
| `PartitionSpec`, `P` | [`engine::Spec::over`] |
| `PartitionSpec.WithSections` | [`engine::Spec::sections`] |
| `PartitionSpec.String`, `Sharding.String` | [`engine::Spec`]; its `Debug` |
| `Sharding`, `Tensor.Sharding` | [`engine::Mesh::spec_of`] |
| `Shard` | [`engine::Mesh::shard`] |
| `WithSharding` | [`engine::Mesh::constrain`] |
| `Tensor.Reshape` | [`tensor::Tape::reshape`] |
| `Tensor.Permute` | [`tensor::Tape::permute`] |
| `Tensor.Transpose` | [`tensor::Tape::transpose`] |
| `Tensor.Expand` | [`tensor::Tape::expand`] |
| `Tensor.Pad` | [`tensor::Tape::pad`] |
| `Tensor.Shrink` | [`tensor::Tape::slice`], [`engine::Engine::shrink`] |
| `Tensor.Flip` | [`tensor::Tape::flip`] |
| `Tensor.Unsqueeze` | [`tensor::Tape::unsqueeze`] |
| `Tensor.Squeeze` | [`tensor::Tape::squeeze`] |
| `Tensor.MatMul` | [`tensor::Tape::matmul`] |
| `Tensor.Gather` | [`tensor::Tape::gather`] |
| `Tensor.ScatterAdd` | [`tensor::Tape::scatter_add`] |
| `Tensor.Scatter` | [`tensor::Tape::scatter`] |
| `Tensor.Flatten` | [`tensor::Tape::flatten`] |
| `Cat` | [`tensor::Tape::cat`] |
| `Stack` | [`tensor::Tape::stack`] |
| `Tensor.Unfold` | [`tensor::Tape::unfold`] |
| `Tensor.SliceScatter` | [`tensor::Tape::slice_scatter`] |
| `Pattern` | [`engine::Pattern`] |
| `NewPattern` | [`engine::Engine::pattern`] |
| `Pattern.Shape` | [`engine::Pattern::shape`] |
| `Pattern.Entries` | [`engine::Pattern::entries`] |
| `Pattern.T` | [`engine::Engine::transposed_pattern`] |
| `Pattern.Degrees` | [`engine::Pattern::degrees`] |
| `Pattern.MatMul` | [`engine::Engine::pattern_sum`] |
| `Pattern.Mean` | [`engine::Engine::pattern_mean`] |
| `Pattern.Max` | [`engine::Engine::pattern_max`] |
| `Tensor.MatMulT` | [`engine::Engine::matmul_t`] |
| `Recording` | [`engine::MeshStep`] |
| `Record`, `RecordInto` | [`engine::Engine::realize`], [`engine::Mesh::record`]; an engine remembers each step by itself, and repeats it without planning or allocating |
| `Recording.Replay`, `Recording.ReplayInto` | [`engine::Engine::realize`], [`engine::Mesh::replay`] |
| `Tensor.Sum` | [`tensor::Tape::sum`] |
| `Tensor.Max` | [`tensor::Tape::max`] |
| `Tensor.Min` | [`tensor::Tape::min`] |
| `Tensor.Mean` | [`tensor::Tape::mean`] |
| `Tensor.Var` | [`tensor::Tape::var`] |
| `Tensor.Softmax` | [`tensor::Tape::softmax`] |
| `Tensor.LogSoftmax` | [`tensor::Tape::log_softmax`] |
| `Tensor.Argmax` | [`tensor::Tape::argmax`] |
| `Tensor.CumSum` | [`tensor::Tape::cumsum`] |
| `Tensor.CumMax` | [`tensor::Tape::cummax`] |
| `Tensor.LogCumSumExp` | [`tensor::Tape::logcumsumexp`] |
| `Tensor.Sort` | [`tensor::Tape::sort`] |
| `Tensor.Argsort` | [`tensor::Tape::argsort`] |
| `Tensor.TopK` | [`tensor::Tape::topk`] |
| `Tensor.Log1p` | [`tensor::Tape::ln1p`] |
| `Tensor.Expm1` | [`tensor::Tape::expm1`] |
| `Tensor.Erf` | [`tensor::Tape::erf`] |
| `Tensor.Erfinv` | [`tensor::Tape::erfinv`] |
| `Tensor.Lgamma` | [`tensor::Tape::lgamma`] |
| `Tensor.Digamma` | [`tensor::Tape::digamma`] |
| `RandGamma` | [`tensor::Tape::rand_gamma`] |
| `RandPoisson` | [`tensor::Tape::rand_poisson`] |
| `DType` | [`engine::DType`] |
| `Elem` | [`tensor::Float`] |
| `Tensor` | [`tensor::Tensor`], [`tensor::Var`], [`engine::Lazy`] |
| `Failed`, `Tensor.Err` | [`Result`]; each operation returns its error |
| `FromSlice` | [`tensor::Tensor::from_vec`], [`engine::Engine::data`] |
| `Full` | [`tensor::Tensor::full`] |
| `Zeros` | [`tensor::Tensor::zeros`] |
| `Ones` | [`tensor::Tensor::ones`] |
| `Scalar` | [`tensor::Tensor::scalar`] |
| `Arange` | [`tensor::Tensor::arange`] |
| `Rand` | [`tensor::Tensor::rand_seeded`], [`tensor::Tensor::rand`] |
| `Randn` | [`tensor::Tensor::randn_seeded`], [`tensor::Tensor::randn`] |
| `Tensor.Shape`, `Tensor.AppendShape` | [`tensor::Tensor::dims`], [`engine::Engine::shape`] |
| `Tensor.Rank` | [`tensor::Shape::ndim`] |
| `Tensor.Size` | [`tensor::Tensor::numel`] |
| `Tensor.DType` | [`engine::Engine::dtype`] |
| `Tensor.String` | [`tensor::Tensor`]; its `Debug` |
| `Tensor.Realize`, `Realize` | [`engine::Engine::realize`]; what a tape computes is there at once |
| `RealizeInto`, `Tensor.Donate` | [`engine::Engine::assign`]; memory that is not read again is used again by itself |
| `Tensor.Data` | [`engine::Engine::data`] |
| `Tensor.Item` | [`tensor::Tensor::item`] |
| `TracedGraph`, `TracedNode`, `Trace` | [`tensor::Recorded`]; the saved graph is open to read by `mim::File::graph` |
| `Gradients` | [`engine::Engine::grad`]; of the gradients too |
| `Grad` | [`tensor::Tape::grad`], [`engine::Engine::grad`] |
| `VJP` | [`tensor::vjp`] |
| `JVP` | [`tensor::jvp`] |
| `Jacobian` | [`tensor::jacobian`] |
| `Hessian` | [`tensor::hessian`] |
| `VMapOption`, `InAxes`, `OutAxes` | [`tensor::Tape::vmap_axes`] |
| `VMap` | [`tensor::Tape::vmap`] |

## text

| Go | Rust |
| :--- | :--- |
| `BERTConfig` | [`text::BertConfig`] |
| `BERT`, `NewBERT` | [`text::Bert`] |
| `BERT.Width` | [`text::Bert::width`] |
| `BERT.Encode` | [`text::Bert::encode`] |
| `BERT.Features` | [`text::Bert::features`] |
| `BERT.Forward` | [`text::Bert::logits`] |
| `BERT.SetHead` | [`text::Bert::set_head`] |
| `BERT.HeadParameters` | [`text::Bert::head_params`] |
| `Pieces` | [`text::Pieces`] |
| `LearnPieces` | [`text::learn_pieces`] |
| `LearnMerges` | [`text::learn_merges`] |
| `Tokenizer`, `NewTokenizer` | [`text::tokenizer::Tokenizer`] |
| `Tokenizer.Size` | [`text::tokenizer::Tokenizer::len`] |
| `Tokenizer.Vocab` | [`text::tokenizer::Tokenizer::vocab`] |
| `Tokenizer.ID` | [`text::tokenizer::Tokenizer::id`] |
| `Tokenizer.Token` | [`text::tokenizer::Tokenizer::token`] |
| `Tokenizer.Tokens` | [`text::tokenizer::Tokenizer::tokens`] |
| `Tokenizer.Encode` | [`text::tokenizer::Tokenizer::encode`] |
| `Tokenizer.PadID` | [`text::tokenizer::Tokenizer::pad_id`] |
| `BuildVocab` | [`text::tokenizer::build_vocab`] |

## text/embed

| Go | Rust |
| :--- | :--- |
| `Pooling` | [`text::Pooling`] |
| `Pooling.String` | [`text::Pooling`]; its `Debug` |
| `Config` | [`text::EncoderConfig`] |
| `IsEncoder` | [`text::is_encoder`] |
| `ReadConfig` | [`text::EncoderConfig::from_metadata`] |
| `Model` | [`text::Encoder`] |
| `Load` | [`text::Encoder::open`] |
| `Model.Reranker` | [`text::Encoder::reranks`] |
| `Model.Width` | [`text::Encoder::width`] |
| `Model.MaxTokens` | [`text::EncoderConfig::context`] |
| `Model.Tokens` | [`text::Encoder::tokens`] |
| `Model.EmbedQueries` | [`text::Encoder::embed_queries`] |
| `Model.EmbedDocuments` | [`text::Encoder::embed_documents`] |
| `Model.Embed` | [`text::Encoder::embed`] |
| `Model.Rank` | [`text::Encoder::rank`] |
| `Sigmoid` | [`text::chance`] |
| `Example` | [`text::Example`] |
| `TeachOptions` | [`text::EncoderTeaching`] |
| `Teach` | [`text::teach_encoder`] |
| `SelfExamples` | [`text::self_examples`] |

## train

| Go | Rust |
| :--- | :--- |
| `DataParallel`, `Parallel`, `NewParallel` | [`train::Trainer::replicas`], [`train::Replica`], [`train::Sharded`]; replicas are for processors, `Sharded` for GPUs |
| `Parallel.Devices`, `Parallel.Replicas` | [`engine::Mesh::size`], [`train::Sharded::mesh`] |
| `Parallel.Close` | [`train::Sharded`]; dropping it |
| `Parallel.Backward`, `Parallel.Step` | [`train::Sharded::step`] |
| `Sharded` | [`train::Sharded`] |
| `Epoch` | [`train::Epoch`] |
| `Batch` | [`train::Step`] |
| `Option` | [`train::Trainer`]; its methods |
| `Loss` | [`train::LossFn`] |
| `Epochs` | [`train::Trainer::epochs`] |
| `Eval` | [`train::Trainer::eval`] |
| `Checkpoint` | [`train::Trainer::checkpoint`] |
| `Schedule` | [`train::Trainer::schedule`] |
| `EarlyStopping` | [`train::Trainer::early_stopping`] |
| `MicroBatch` | [`train::Trainer::micro_batch`] |
| `MemoryBudget` | [`train::Trainer::memory_budget`] |
| `LossScale` | [`train::Trainer::loss_scale`] |
| `DynamicLossScale` | [`train::Trainer::dynamic_loss_scale`] |
| `PreciseBatchNorm` | [`train::Trainer::precise_batch_norm`] |
| `OnEpoch` | [`train::Trainer::on_epoch`] |
| `OnBatch` | [`train::Trainer::on_step`] |
| `Progress` | [`train::Trainer::progress`] |
| `Fit` | [`train::Trainer::fit`] |
| `Evaluate` | [`train::evaluate`] |

## tree

| Go | Rust |
| :--- | :--- |
| `GradientBoosting` | [`ml::GradientBoostingRegressor::fit`], [`ml::GradientBoostingClassifier::fit`] |
| `Category` | [`ml::Category`] |
| `Categorical` | [`ml::GradientBoostingRegressor::categorical`], [`ml::RandomForestRegressor::categorical`] |
| `RandomForest` | [`ml::RandomForestRegressor::fit`], [`ml::RandomForestClassifier::fit`] |
| `DecisionTree` | [`ml::DecisionTreeRegressor::fit`], [`ml::DecisionTreeClassifier::fit`] |
| `Group` | [`ml::Group`], [`ml::TcpGroup`] |
| `Group.Rank` | [`ml::Group::rank`] |
| `Group.Size` | [`ml::Group::size`] |
| `Group.Sum` | [`ml::Group::sum`] |
| `Shared` | [`ml::GradientBoostingRegressor::fit_shared`], [`ml::GradientBoostingClassifier::fit_shared`] |
| `IsolationForest` | [`ml::IsolationForest::fit`] |
| `Merge` | [`ml::FittedRandomForestRegressor::merge`], [`ml::FittedRandomForestClassifier::merge`], [`ml::FittedGradientBoostingRegressor::merge`], [`ml::FittedGradientBoostingClassifier::merge`] |
| `Shape`, `Module`, `NewModule`, `Model.Shape`, `Model.Module`, `Module.Shape`, `Module.Model` | [`ml::Export`], [`ml::Restore`] |
| `CatTables` | [`ml::Categories`] |
| `Module.Forward`, `Walker`, `Model.Walker`, `Walker.Forward` | [`ml::TableModel::answers`] |
| `Objective` | [`ml::Loss`] |
| `Poisson` | [`ml::Loss::Poisson`] |
| `Tweedie` | [`ml::Loss::Tweedie`] |
| `Quantile` | [`ml::Loss::Quantile`] |
| `Loss` | [`ml::GradientBoostingRegressor::loss`] |
| `Objective.String` | [`ml::Loss`]; its `Debug` |
| `Option` | [`ml::GradientBoostingRegressor`], [`ml::RandomForestRegressor`]; their methods |
| `Trees` | [`ml::GradientBoostingRegressor::n_rounds`], [`ml::RandomForestRegressor::new`], [`ml::IsolationForest::new`] |
| `LearningRate` | [`ml::GradientBoostingRegressor::learning_rate`] |
| `MaxDepth` | [`ml::GradientBoostingRegressor::max_depth`], [`ml::RandomForestRegressor::max_depth`] |
| `MinLeaf` | [`ml::DecisionTreeRegressor::min_samples_leaf`], [`ml::RandomForestRegressor::min_samples_leaf`] |
| `MinWeight` | [`ml::GradientBoostingRegressor::min_child_weight`] |
| `MinGain`, `Gamma` | [`ml::GradientBoostingRegressor::gamma`] |
| `L2` | [`ml::GradientBoostingRegressor::lambda`] |
| `L1` | [`ml::GradientBoostingRegressor::alpha`] |
| `MaxDeltaStep` | [`ml::GradientBoostingRegressor::max_delta_step`] |
| `PosWeight` | [`ml::GradientBoostingClassifier::pos_weight`] |
| `ColSampleLevel` | [`ml::GradientBoostingRegressor::colsample_bylevel`] |
| `ColSampleNode` | [`ml::GradientBoostingRegressor::colsample_bynode`] |
| `Subsample` | [`ml::GradientBoostingRegressor::subsample`] |
| `ColSample` | [`ml::GradientBoostingRegressor::colsample_bytree`] |
| `PerNode` | [`ml::RandomForestRegressor::max_features`] |
| `Bins` | [`ml::GradientBoostingRegressor::max_bins`] |
| `Classes` | [`ml::GradientBoostingClassifier::n_classes`] |
| `Seed` | [`random::Rng::seed_from_u64`]; `fit` takes the generator |
| `Workers` | see "Threads" |
| `Validation` | [`ml::GradientBoostingRegressor::fit_with_validation`], [`ml::GradientBoostingRegressor::early_stopping`] |
| `Bootstrap` | [`ml::RandomForestRegressor::bootstrap`] |
| `Samples` | [`ml::IsolationForest::max_samples`] |
| `Progress` | [`watch::with`] |
| `Monotone` | [`ml::GradientBoostingRegressor::monotone`] |
| `Link` | [`ml::Answers`] |
| `Model` | [`ml::FittedGradientBoostingRegressor`], [`ml::FittedGradientBoostingClassifier`], [`ml::FittedRandomForestRegressor`], [`ml::FittedRandomForestClassifier`], [`ml::FittedDecisionTreeRegressor`], [`ml::FittedDecisionTreeClassifier`], [`ml::FittedIsolationForest`] |
| `Tree` | [`ml::FittedTree`] |
| `Tree.Nodes` | [`ml::FittedTree::node`] |
| `Model.Predict` | [`ml::FittedGradientBoostingRegressor::predict`] |
| `Model.Class` | [`ml::FittedGradientBoostingClassifier::predict`] |
| `LoadXGBoost` | [`ml::load_xgboost`] |
| `XGBoost`, `XGBoostOptions` | [`ml::xgboost_params`] |

## vision

| Go | Rust |
| :--- | :--- |
| `Box` | [`vision::boxes::BBox`] |
| `Box.Area` | [`vision::boxes::BBox::area`] |
| `IoU`, `BoxIoU` | [`vision::boxes::iou`] |
| `Detection` | [`vision::boxes::Detection`] |
| `NMS` | [`vision::boxes::nms`] |
| `GIoULoss` | [`vision::boxes::giou_loss`] |
| `AveragePrecision` | [`vision::boxes::average_precision`] |
| `Backbone` | [`vision::detect::Backbone`] |
| `Backbone.Channels` | [`vision::detect::Backbone::channels`] |
| `Backbone.Stride` | [`vision::detect::Backbone::stride`] |
| `ResNet.Backbone` | [`vision::ResNet::into_backbone`] |
| `TinyBackbone` | [`vision::detect::TinyBackbone`] |
| `Detector`, `NewDetector` | [`vision::detect::Detector`] |
| `Detector.Classes` | [`vision::detect::Detector::classes`] |
| `Detector.Forward` | [`vision::detect::Detector::forward`] |
| `DetectionTargets` | [`vision::detect::DetectionTargets`] |
| `Detector.Targets` | [`vision::detect::Detector::targets`] |
| `Detector.Loss` | [`vision::detect::Detector::loss`] |
| `Detector.Detect` | [`vision::detect::Detector::detect`] |
| `MobileNetV2`, `NewMobileNetV2` | [`vision::MobileNetV2`] |
| `MobileNetV2.Features` | [`vision::MobileNetV2::features`] |
| `MobileNetV2.Forward` | [`vision::MobileNetV2::forward`] |
| `MobileNetV2.Width` | [`vision::MobileNetV2::width`] |
| `MobileNetV2.SetHead` | [`vision::MobileNetV2::set_head`] |
| `MobileNetV2.HeadParameters` | [`vision::MobileNetV2::head_params`] |
| `ResNet` | [`vision::ResNet`] |
| `ResNet18` | [`vision::ResNet::resnet18`] |
| `ResNet34` | [`vision::ResNet::resnet34`] |
| `ResNet50` | [`vision::ResNet::resnet50`] |
| `ResNet.Features` | [`vision::ResNet::features`] |
| `ResNet.Forward` | [`vision::ResNet::forward`] |
| `ResNet.Width` | [`vision::ResNet::width`] |
| `ResNet.SetHead` | [`vision::ResNet::set_head`] |
| `ResNet.HeadParameters` | [`vision::ResNet::head_params`] |
| `UNet`, `NewUNet` | [`vision::UNet`] |
| `UNet.Forward` | [`vision::UNet::forward`] |
| `MeanIoU` | [`vision::boxes::mean_iou`] |
| `Model` | [`vision::Model`] |
| `Model.Features` | [`vision::Model::features`] |
| `Model.Width` | [`vision::Model::width`] |
| `Model.SetHead` | [`vision::Model::set_head`] |
| `Model.HeadParameters` | [`vision::Model::head_params`] |
| `Option` | [`vision::VisionOptions`] |
| `Channels` | [`vision::VisionOptions::channels`] |
| `Small` | [`vision::VisionOptions::small`] |
| `Width` | [`vision::VisionOptions::width`] |
| `Dropout` | [`vision::VisionOptions::dropout`] |
| `ViT`, `NewViT` | [`vision::Vit`] |
| `ViTConfig` | [`vision::VitConfig`] |
| `ViT.Features` | [`vision::Vit::features`] |
| `ViT.Forward` | [`vision::Vit::forward`] |
| `ViT.Width` | [`vision::Vit::width`] |
| `ViT.SetHead` | [`vision::Vit::set_head`] |
| `ViT.HeadParameters` | [`vision::Vit::head_params`] |

## vision/clip

| Go | Rust |
| :--- | :--- |
| `Config` | [`vision::ClipConfig`] |
| `Tower` | [`vision::Tower`] |
| `Model` | [`vision::Clip`] |
| `Load` | [`vision::Clip::open`] |
| `Model.Tokenizer`, `Tokenizer`, `Tokenizer.Encode` | [`vision::Clip::tokens`] |
| `Model.Scale` | [`vision::Clip::scale`] |
| `Model.EmbedPixels` | [`vision::Clip::embed_pixels_into`] |
| `Model.PatchFeatures` | [`vision::Clip::patches_into`] |
| `Model.EmbedImages` | [`vision::Clip::embed_images`] |
| `Model.EmbedTexts` | [`vision::Clip::embed_texts`] |
| `Similarity` | [`vision::similarity`] |
| `Model.Scores` | [`vision::Clip::scores_into`] |
| `Model.Prepare` | [`vision::Clip::prepare_into`] |
| `Pair` | [`vision::Captioned`] |
| `TeachOptions` | [`vision::ClipTeaching`] |
| `Teach` | [`vision::teach_clip`] |
| `LearnVocab` | [`text::learn_clip_vocab`] |

## vision/vlm

| Go | Rust |
| :--- | :--- |
| `Tokenizer` | [`vision::TextCodec`] |
| `Tokenizer.Encode` | [`vision::TextCodec::encode_into`] |
| `Tokenizer.Decode` | [`vision::TextCodec::decode_into`] |
| `Config` | [`vision::VlmConfig`] |
| `Projector`, `Projector.Forward` | [`vision::Vlm::projector`] |
| `Model` | [`vision::Vlm`] |
| `New` | [`vision::Vlm::new`] |
| `Model.See` | [`vision::Vlm::see_into`] |
| `Model.Loss` | [`vision::Vlm::loss`] |
| `Model.Parameters` | [`vision::Vlm::projector_mut`] |
| `Model.Ask` | [`vision::Vlm::ask`] |
| `FieldQuestion` | [`vision::field_question`] |
| `Model.Fields` | [`vision::Vlm::fields`] |
| `Example` | [`vision::Example`] |
| `FieldExamples` | [`vision::field_examples`] |
| `TrainOptions` | [`vision::VlmTraining`] |
| `Model.Train` | [`vision::Vlm::train`] |
| `Model.Save` | [`vision::Vlm::save`] |
| `Load` | [`vision::Vlm::open`] |
