//! The set of price rows, unique by `(substrate, provider, sku)`. Inserting a row with an existing key replaces it, so a
//! later price file overrides an earlier one. Iteration order is insertion order, which keeps output deterministic.

use crate::row::{PriceRow, Substrate};

#[derive(Clone, Debug, Default)]
pub struct Catalog {
    rows: Vec<PriceRow>,
}

impl Catalog {
    pub fn new() -> Catalog {
        Catalog::default()
    }

    /// Replaces a row with the same key in place (keeping its position), or appends.
    pub fn insert(&mut self, row: PriceRow) {
        match self.rows.iter().position(|r| r.key() == row.key()) {
            Some(i) => self.rows[i] = row,
            None => self.rows.push(row),
        }
    }

    pub fn extend(&mut self, rows: impl IntoIterator<Item = PriceRow>) {
        rows.into_iter().for_each(|r| self.insert(r));
    }

    pub fn rows(&self) -> &[PriceRow] {
        &self.rows
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn get(&self, substrate: Substrate, provider: &str, sku: &str) -> Option<&PriceRow> {
        self.rows.iter().find(|r| r.key() == (substrate, provider, sku))
    }

    /// Every row of a provider and sku, any substrate, in insertion order.
    pub fn by_provider_sku<'a>(&'a self, provider: &'a str, sku: &'a str) -> impl Iterator<Item = &'a PriceRow> {
        self.rows.iter().filter(move |r| r.provider == provider && r.sku == sku)
    }
}
