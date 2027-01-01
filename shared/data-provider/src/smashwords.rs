//! One-time acquisition for authorized Smashwords corpora. The operator
//! determines eligibility before import. A free listing is not a licence.
use anyhow::{anyhow, ensure, Context, Result};
use reqwest::{Client, Url};
use std::{collections::HashSet, io::Write, path::Path, time::Duration};
use superdocuments::epub;

const SITE: &str = "https://www.smashwords.com";
const HTML: usize = 2 << 20;
const BOOK: usize = 32 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Txt,
    Epub,
    All,
}

pub struct Category {
    pub id: u32,
    pub pages: usize,
    pub page_items: usize,
    pub format: Format,
    pub keep_epub: bool,
}

#[derive(serde::Serialize)]
pub struct Receipt {
    pub book_id: u64,
    pub source: String,
    pub source_sha256: String,
    pub text_sha256: String,
    pub text_bytes: usize,
    pub text_file: String,
    pub epub_file: Option<String>,
}

fn digest(data: &[u8]) -> String {
    peregrine_core::sha256(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn resolve(href: &str) -> Result<Url> {
    let base = Url::parse(SITE)?;
    let url = base.join(&href.replace("&amp;", "&"))?;
    ensure!(
        url.origin() == base.origin()
            && url.username().is_empty()
            && url.password().is_none()
            && url.fragment().is_none(),
        "unexpected Smashwords link"
    );
    Ok(url)
}

fn links(html: &[u8], listing: bool, wanted: Format) -> Result<Vec<(Url, Format)>> {
    let dom = tl::parse(std::str::from_utf8(html)?, tl::ParserOptions::default())?;
    let parser = dom.parser();
    let anchors: Box<dyn Iterator<Item = tl::NodeHandle> + '_> = if listing {
        Box::new(dom.query_selector("a").unwrap())
    } else {
        let body = dom
            .get_element_by_id("pageContentFull")
            .and_then(|h| h.get(parser))
            .and_then(|n| n.as_tag())
            .context("missing book content")?;
        Box::new(body.query_selector(parser, "a").unwrap())
    };
    let mut out = Vec::new();
    for h in anchors {
        let Some(tag) = h.get(parser).and_then(|n| n.as_tag()) else {
            continue;
        };
        let a = tag.attributes();
        let kind = if listing {
            if !a.is_class_member("library-title") {
                continue;
            }
            Format::All
        } else {
            let Some(title) = a.get("title").flatten() else {
                continue;
            };
            let kind = match title.as_utf8_str().as_ref() {
                "Plain text; contains no formatting" => Format::Txt,
                t if t.starts_with("Supported by many apps and devices (") => Format::Epub,
                _ => continue,
            };
            if wanted != Format::All && kind != wanted {
                continue;
            }
            kind
        };
        let href = a.get("href").flatten().context("missing link")?;
        let url = resolve(&href.as_utf8_str())?;
        if !listing {
            ensure!(
                url.path().starts_with("/books/download/"),
                "unexpected download path"
            );
            if out.iter().any(|(_, k)| *k == kind) {
                continue;
            }
        }
        out.push((url, kind));
        ensure!(out.len() <= 200, "excessive listing");
    }
    Ok(out)
}

fn book_id(url: &Url) -> Result<u64> {
    let id = url
        .path()
        .strip_prefix("/books/view/")
        .context("unexpected book path")?
        .trim_end_matches('/')
        .parse::<u64>()?;
    ensure!(id > 0, "invalid book id");
    Ok(id)
}

async fn get(client: &Client, url: Url, limit: usize) -> Result<Vec<u8>> {
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut res = client.get(url).send().await?;
    ensure!(
        res.status() == reqwest::StatusCode::OK,
        "unexpected HTTP status {}",
        res.status()
    );
    ensure!(
        res.content_length().unwrap_or(0) <= limit as u64,
        "response too large"
    );
    let mut data = Vec::new();
    while let Some(chunk) = res.chunk().await? {
        ensure!(chunk.len() <= limit - data.len(), "response too large");
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

/// Call the sink once per available format, in listing order. Use a trusted
/// output directory, or commit the text bytes directly to Lorelake.
pub async fn download(
    category: &Category,
    sink: impl FnMut(Receipt, &[u8], Option<&[u8]>) -> Result<()>,
) -> Result<usize> {
    let client = Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(45))
        .https_only(true)
        .user_agent("Peregrine-Dataset-Importer/1")
        .build()?;
    crawl(category, |url, limit| get(&client, url, limit), sink).await
}

async fn crawl<F: std::future::Future<Output = Result<Vec<u8>>>>(
    category: &Category,
    mut fetch: impl FnMut(Url, usize) -> F,
    mut sink: impl FnMut(Receipt, &[u8], Option<&[u8]>) -> Result<()>,
) -> Result<usize> {
    ensure!(
        category.id > 0
            && (1..=100).contains(&category.pages)
            && (1..=200).contains(&category.page_items),
        "invalid pagination"
    );
    let mut seen = HashSet::new();
    let mut count = 0;
    for page in 0..category.pages {
        let url = resolve(&format!(
            "/books/category/{}/downloads/0/free/any/{}",
            category.id,
            page * category.page_items
        ))?;
        let listing = fetch(url, HTML).await?;
        for (book, _) in links(&listing, true, category.format)? {
            let id = book_id(&book)?;
            if !seen.insert(id) {
                continue;
            }
            let detail = fetch(book, HTML).await?;
            for (mut url, kind) in links(&detail, false, category.format)? {
                let source = fetch(url.clone(), BOOK).await?;
                url.set_query(None);
                let (text, suffix) = match kind {
                    Format::Txt => {
                        let text = std::str::from_utf8(&source)?;
                        ensure!(
                            !text
                                .trim_start_matches('\u{feff}')
                                .trim_start()
                                .starts_with('<')
                                && !text.contains('\0'),
                            "unexpected text response"
                        );
                        (text.to_owned(), "txt")
                    }
                    Format::Epub => {
                        let book = epub::read(&source).map_err(|e| anyhow!(e))?;
                        (
                            epub::extract_text(&book, &source).map_err(|e| anyhow!(e))?,
                            "epub",
                        )
                    }
                    Format::All => unreachable!(),
                };
                ensure!(!text.trim().is_empty(), "empty book");
                let keep = kind == Format::Epub && category.keep_epub;
                let receipt = Receipt {
                    book_id: id,
                    source: url.to_string(),
                    source_sha256: digest(&source),
                    text_sha256: digest(text.as_bytes()),
                    text_bytes: text.len(),
                    text_file: format!("{id}-{suffix}.txt"),
                    epub_file: keep.then(|| format!("{id}.epub")),
                };
                sink(receipt, text.as_bytes(), keep.then_some(source.as_slice()))?;
                count += 1;
            }
        }
    }
    ensure!(count > 0, "no matching books downloaded");
    Ok(count)
}

fn publish(path: &Path, data: &[u8]) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().context("missing directory")?)?;
    tmp.write_all(data)?;
    tmp.as_file().sync_all()?;
    match tmp.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
            let meta = path.symlink_metadata()?;
            ensure!(
                meta.is_file() && meta.len() == data.len() as u64 && std::fs::read(path)? == data,
                "output conflict at {}",
                path.display()
            );
            Ok(())
        }
        Err(e) => Err(e.into()),
    }
}

pub async fn download_to(
    category: &Category,
    dir: &Path,
    mut manifest: impl Write,
) -> Result<usize> {
    std::fs::create_dir_all(dir)?;
    download(category, |receipt, text, source| {
        if let (Some(name), Some(data)) = (&receipt.epub_file, source) {
            publish(&dir.join(name), data)?;
        }
        publish(&dir.join(&receipt.text_file), text)?;
        serde_json::to_writer(&mut manifest, &receipt)?;
        writeln!(manifest)?;
        Ok(())
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use zip::{write::SimpleFileOptions, ZipWriter};
    fn fixture() -> Vec<u8> {
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        for (name, body) in [
            ("mimetype", "application/epub+zip"),
            (
                "META-INF/container.xml",
                r#"<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#,
            ),
            (
                "book.opf",
                r#"<package xmlns="http://www.idpf.org/2007/opf" version="3.0"><manifest><item id="a" href="a.xhtml" media-type="application/xhtml+xml"/><item id="b" href="b.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="b"/><itemref idref="a"/></spine></package>"#,
            ),
            ("a.xhtml", "<html><body><p>Second chapter</p></body></html>"),
            ("b.xhtml", "<html><body><p>First chapter</p></body></html>"),
        ] {
            writer
                .start_file(
                    name,
                    SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored),
                )
                .unwrap();
            writer.write_all(body.as_bytes()).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }
    #[tokio::test]
    async fn pages_formats_and_spine_order() {
        let category = Category {
            id: 1245,
            pages: 2,
            page_items: 20,
            format: Format::All,
            keep_epub: true,
        };
        let mut calls = Vec::new();
        let mut names = Vec::new();
        let count=crawl(&category,|url,_|{
            calls.push(url.path().to_owned());
            std::future::ready(Ok(match url.path(){
                "/books/category/1245/downloads/0/free/any/0"|"/books/category/1245/downloads/0/free/any/20"=>
                    br#"<a class="other library-title" href="/books/view/42">Book</a>"#.to_vec(),
                "/books/view/42"=>br#"<div id="pageContentFull"><a title="Plain text; contains no formatting" href="/books/download/42/txt?token=secret">Text</a><a title="Supported by many apps and devices (example)" href="/books/download/42/epub">EPUB</a></div>"#.to_vec(),
                "/books/download/42/txt"=>b"Text data".to_vec(),
                "/books/download/42/epub"=>fixture(),
                _=>panic!("unexpected URL")
            }))
        },|r,text,source|{
            assert!(!r.source.contains("secret"));
            assert_eq!(r.text_sha256,digest(text));
            if r.epub_file.is_some(){
                let s=std::str::from_utf8(text)?;
                assert!(s.find("First chapter").unwrap()<s.find("Second chapter").unwrap());
                assert_eq!(source.unwrap(),fixture());
            }else{assert_eq!(text,b"Text data");assert!(source.is_none());}
            names.push(r.text_file);
            Ok(())
        }).await.unwrap();
        assert_eq!(names, ["42-txt.txt", "42-epub.txt"]);
        assert_eq!((count, calls.len()), (2, 5));
    }
    #[test]
    fn origin_and_output_conflicts() {
        for bad in [
            "//other.example/books/view/1",
            "http://www.smashwords.com/books/view/1",
            "https://user@www.smashwords.com/",
        ] {
            assert!(resolve(bad).is_err());
        }
        assert!(book_id(&resolve("/books/view/foo").unwrap()).is_err());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("1.txt");
        publish(&path, b"first").unwrap();
        publish(&path, b"first").unwrap();
        assert!(publish(&path, b"other").is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"first");
    }
}
