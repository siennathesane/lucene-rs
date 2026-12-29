//! Searching: queries, scoring (BM25) and top-k collection.

mod bulk;
mod collector;
mod page;
pub use page::{FieldDoc, MissingValue, Selector, Sort, SortField, SortOrder};
pub mod function;

pub use function::{DoubleValuesSource, FunctionRangeQuery, FunctionScoreQuery};
pub mod highlight;
pub mod intervals;
pub mod mlt;
pub mod query;
mod scorer;
mod searcher;
pub mod span;
mod term_scorer;
mod util;

pub use highlight::{HighlightPassage, Highlighter};
pub use query::{BooleanQuery, MultiPhraseQuery, Occur, PhraseQuery, Query, SynonymQuery};
pub use searcher::SimilarityConfig;
pub use searcher::{
    IndexSearcher, ScoreDoc, TOTAL_HITS_THRESHOLD, TopDocs, TotalHits, TotalHitsRelation,
};
pub use span::SpanQuery;
