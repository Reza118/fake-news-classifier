from fake_news.preprocessing import text_cleaning

def test_clean_text_lowercase(): 
    txt1 = text_cleaning.clean_text("FAKE News", lowercase=True)
    txt2 = text_cleaning.clean_text("FAKE News", lowercase=False)


    assert txt1 == "fake news"
    assert txt2 == "FAKE News"

def test_clean_text_remove_html(): 
    txt1 = text_cleaning.clean_text("<p>Hello</p>", lowercase=False, remove_html=True)
    txt2 = text_cleaning.clean_text("<p>Breaking <b>News</b></p>", lowercase=True, remove_html=False)

    assert txt1 == "Hello"
    assert txt2 == "<p>breaking <b>news</b></p>"

def test_clean_text_remove_url(): 
    txt1 = text_cleaning.clean_text("Read more at https://example.com/news", lowercase=False, remove_urls=True)
    txt2 = text_cleaning.clean_text("http://example.com is Enough.", lowercase=True, remove_urls=True)
    txt3 = text_cleaning.clean_text("Go to: www.example.com and register.", lowercase=False, remove_urls=True)
    txt4 = text_cleaning.clean_text("https://example.com/news", lowercase=True, remove_urls=True)
    txt5 = text_cleaning.clean_text("Go to: www.example.com and register.", lowercase=False, remove_urls=False)

    assert txt1 == "Read more at "
    assert txt2 == " is enough."
    assert txt3 == "Go to:  and register."
    assert txt4 == ""
    assert txt5 == "Go to: www.example.com and register."

def test_clean_text_remove_punctuation(): 
    txt1 = text_cleaning.clean_text("Hello World!", remove_punctuation=False, lowercase=False)
    txt2 = text_cleaning.clean_text("She isn't fat! Really?!", remove_punctuation=True, lowercase=False)

    assert txt1 == "Hello World!"
    assert txt2 == "She isnt fat Really"

def test_clean_text_normalize_whitespace(): 
    txt1 = text_cleaning.clean_text("Breaking     News   Today" , normalize_whitespace=True)
    txt2 = text_cleaning.clean_text("Breaking     News   Today", normalize_whitespace=False)

    assert txt1 == "Breaking News Today"
    assert txt2 == "Breaking     News   Today"

def test_clean_text_all_features(): 
    txt1 = text_cleaning.clean_text("<p>BREAKING News!</p> Visit https://example.com  NOW." , normalize_whitespace=True, remove_punctuation=True
                                    , remove_urls=True, remove_html=True, lowercase=True)

    assert txt1 == "breaking news visit now"
    
    
def test_clean_text_invalid_input():
    txt1 = text_cleaning.clean_text(None ,
                                    normalize_whitespace=True,
                                    remove_punctuation=True,
                                    remove_urls=True,
                                    remove_html=True,
                                    lowercase=True)
    txt2 = text_cleaning.clean_text(float('nan') ,
                                    normalize_whitespace=True,
                                    remove_punctuation=True,
                                    remove_urls=True,
                                    remove_html=True,
                                    lowercase=True)
    txt3 = text_cleaning.clean_text(123 ,
                                    normalize_whitespace=True,
                                    remove_punctuation=True,
                                    remove_urls=True,
                                    remove_html=True,
                                    lowercase=True)
    txt4 = text_cleaning.clean_text(True ,
                                    normalize_whitespace=True,
                                    remove_punctuation=True,
                                    remove_urls=True,
                                    remove_html=True,
                                    lowercase=True)
    
    assert txt1 == ""
    assert txt2 == ""
    assert txt3 == ""
    assert txt4 == ""

def test_clean_text_empty_input():
    txt1 = text_cleaning.clean_text("" ,
                                        normalize_whitespace=True,
                                        remove_punctuation=True,
                                        remove_urls=True,
                                        remove_html=True,
                                        lowercase=True)
    txt2 = text_cleaning.clean_text("   " ,
                                    normalize_whitespace=True,
                                    remove_punctuation=True,
                                    remove_urls=True,
                                    remove_html=True,
                                    lowercase=True)
    txt3 = text_cleaning.clean_text("\t\n" ,
                                    normalize_whitespace=True,
                                    remove_punctuation=True,
                                    remove_urls=True,
                                    remove_html=True,
                                    lowercase=True)
    assert txt1 == ""
    assert txt2 == ""
    assert txt3 == ""

# Added later after first training and discovering that 'Reuters' can bias the learning
def test_clean_reuters_text():
    txt1 = text_cleaning.clean_text(
        "WASHINGTON (Reuters) - The news begins here.",
        remove_reuters_marker=True
    )
    
    txt2 = text_cleaning.clean_text(
        "The Reuters report was published yesterday.",
        remove_reuters_marker=True
    )

    txt3 = text_cleaning.clean_text(
        "The news mentions Reuters in the middle.",
        remove_reuters_marker=True
    )

    txt4 = text_cleaning.clean_text(
        "WASHINGTON (Reuters) - The news begins here.",
        remove_reuters_marker=False
    )

    assert txt1 == "The news begins here."
    assert txt2 == "The Reuters report was published yesterday."
    assert txt3 == "The news mentions Reuters in the middle."
    assert txt4 == "WASHINGTON (Reuters) - The news begins here."