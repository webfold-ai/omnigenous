use anyhow::{bail, Result};
use peregrine_core::Args;
use peregrine_data_provider::smashwords::{download_to, Category, Format};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args = Args::parse(std::env::args().skip(1));
    if args.flag("help") {
        println!("smashwords-downloader -id 1245 -pages 7 -pageitems 20 -format txt|epub|all -overwriteSource=true -data_dir ./data");
        return Ok(());
    }
    let category = Category {
        id: args.value_or("id", "1245").parse()?,
        pages: args.value_or("pages", "7").parse()?,
        page_items: args.value_or("pageitems", "20").parse()?,
        format: match args.value_or("format", "txt").as_str() {
            "txt" => Format::Txt,
            "epub" => Format::Epub,
            "all" => Format::All,
            _ => bail!("expected txt, epub or all"),
        },
        keep_epub: !args.value_or("overwriteSource", "true").parse::<bool>()?,
    };
    let dir = args.value_or("data_dir", "./data");
    download_to(&category, std::path::Path::new(&dir), std::io::stdout()).await?;
    Ok(())
}
