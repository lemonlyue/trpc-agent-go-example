package main

import (
	"context"
	"fmt"

	"github.com/google/uuid"
	"trpc.group/trpc-go/trpc-agent-go/agent/llmagent"
	"trpc.group/trpc-go/trpc-agent-go/knowledge"
	"trpc.group/trpc-go/trpc-agent-go/knowledge/document"
	ollamaEmbedder "trpc.group/trpc-go/trpc-agent-go/knowledge/embedder/ollama"
	knowledgetool "trpc.group/trpc-go/trpc-agent-go/knowledge/tool"
	"trpc.group/trpc-go/trpc-agent-go/knowledge/vectorstore"
	"trpc.group/trpc-go/trpc-agent-go/knowledge/vectorstore/pgvector"
	"trpc.group/trpc-go/trpc-agent-go/knowledge/vectorstore/qdrant"
	"trpc.group/trpc-go/trpc-agent-go/log"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/model/anthropic"
	"trpc.group/trpc-go/trpc-agent-go/runner"
	"trpc.group/trpc-go/trpc-agent-go/tool"

	sessioninmemory "trpc.group/trpc-go/trpc-agent-go/session/inmemory"
)

// agentName agent名称
const agentName = "cs-chat"

func main() {
	// bytedance
	modelInstance := anthropic.New(
		"GLM-4.7",
		anthropic.WithBaseURL("https://ark.cn-beijing.volces.com/api/coding"),
		anthropic.WithAPIKey(""),
	)
	//modelInstance := ollamaModel.New(
	//	"qwen2.5:7b",
	//	ollamaModel.WithHost("http://localhost:11434"),
	//)
	ctx := context.Background()
	store, err := initPgvectorStore()
	//store, err := initQdrantStore(ctx)
	if err != nil {
		log.Fatalf("initQdrantVectorStore: %v", err)
	}
	err = add(ctx, store)
	if err != nil {
		log.Fatalf("add: %v", err)
	}

	embedderInstance := ollamaEmbedder.New(
		ollamaEmbedder.WithHost("http://localhost:11434"),
		ollamaEmbedder.WithModel("nomic-embed-text:latest"),
	)

	if err != nil {
		log.Fatalf("rerankerInstance.New: %v", err)
	}

	kb := knowledge.New(
		knowledge.WithVectorStore(store),
		knowledge.WithEmbedder(embedderInstance),
	)
	searchTool := knowledgetool.NewKnowledgeSearchTool(kb,
		knowledgetool.WithMaxResults(10),
		knowledgetool.WithMinScore(0.0),
	)

	agent := llmagent.New(
		agentName,
		llmagent.WithModel(modelInstance),
		//llmagent.WithInstruction("你是一个助手，必须仅基于提供的知识库内容回答问题。如果知识库中没有相关信息，请明确告知用户，不要编造答案。"),
		llmagent.WithTools([]tool.Tool{
			searchTool,
		}),
	)

	// Create runner
	r := runner.NewRunner(
		"dir-chat",
		agent,
		runner.WithSessionService(sessioninmemory.NewSessionService()),
	)
	defer r.Close()

	// Test query
	fmt.Println("\n🔍 Searching knowledge base...")
	eventChan, err := r.Run(ctx, "user", "session-1",
		model.NewUserMessage("说说水果的产地和营养。"))
	if err != nil {
		log.Fatalf("Run failed: %v", err)
	}

	fmt.Print("🤖 Response: ")
	for evt := range eventChan {
		if evt.Response == nil {
			continue
		}

		// 检查工具调用
		for _, choice := range evt.Response.Choices {
			// 工具调用
			if len(choice.Message.ToolCalls) > 0 {
				for _, tc := range choice.Message.ToolCalls {
					fmt.Printf("\n🔧 工具调用: %s, 参数: %s\n", tc.Function.Name, string(tc.Function.Arguments))
				}
			}
			// 工具响应
			if choice.Message.Role == "tool" && choice.Message.Content != "" {
				fmt.Printf("📋 工具结果: %s\n", choice.Message.Content)
			}
			// Assistant 内容
			if choice.Message.Role == "assistant" && choice.Message.Content != "" {
				fmt.Printf("💬 %s\n", choice.Message.Content)
			}
		}
	}
}

func add(ctx context.Context, store vectorstore.VectorStore) error {
	knowledgeInfos := []string{
		"人工智能大模型是一种基于深度学习的算法模型，通过海量数据进行训练，能够理解文本、生成内容、回答问题、完成翻译和逻辑推理。常见的大模型包括GPT系列、LLaMA、Qwen等。",
		"向量数据库专门用于存储和检索高维向量数据，在RAG架构中扮演核心角色，能够快速找到与用户查询语义最相似的文本片段，Qdrant是目前最流行的开源向量数据库之一。",
		"RAG是检索增强生成技术，它不修改大模型本身，而是从外部知识库检索相关信息，再交给大模型生成答案，有效解决大模型幻觉、知识过时等问题。",
		"Python是一种简洁易读的编程语言，广泛用于数据分析、人工智能、Web开发、自动化脚本，语法简单，生态丰富，非常适合初学者入门。",
		"Ollama是一个本地运行大模型的工具，支持一键部署各种开源LLM和嵌入模型，例如nomic-embed-text就是常用的文本向量模型，输出维度为768。",
		"高效学习的核心方法包括主动回忆、间隔重复、费曼技巧和刻意练习，被动阅读效率很低，真正的学习来自于输出、总结和不断复盘。",
		"睡眠对大脑记忆至关重要，深度睡眠阶段大脑会清理代谢废物，并将短期记忆转化为长期记忆，成年人每天建议保持3-4小时高质量睡眠。",
		"云计算提供按需获取的计算资源，包括服务器、存储、数据库、网络等，主流云平台有AWS、阿里云、腾讯云、微软Azure，无需自己购买物理硬件。",
		"产品经理的核心工作是挖掘用户需求、定义产品功能、规划产品路线图、协调研发与设计，最终交付满足用户价值的可用产品。",
		"自然语言处理NLP是人工智能的分支，让机器理解人类语言，包括分词、语义理解、情感分析、文本分类、问答系统等技术方向。",
		"家庭常见的侏儒仓鼠日常主要喂食谷物粮、杂粮、少量果蔬作为饲料。",
		"家庭常见的小仓鼠日常主要喂食谷物粮、杂粮、少量果蔬作为饲料。",
		"日常饲养的家养小龟苗主要以龟粮、小鱼虾、果蔬类食物为食。",
		"日常饲养的家养小乌龟主要以龟粮、小鱼虾、果蔬类食物为食。",
		"室内养护的常见观叶小盆栽适合用静置后的自来水、雨水或井水浇灌。",
		"室内养护的常见花叶盆栽适合用静置后的自来水、雨水或井水浇灌。",
		"室内养护的常见绿叶盆栽适合用静置后的自来水、雨水或井水浇灌。",
		"常见的花色家养小型观赏鱼一般以鱼粮、红虫、水蚤等作为主要食物。",
		"常见的金色家养小型观赏鱼一般以鱼粮、红虫、水蚤等作为主要食物。",
		"常见的白色家养小型观赏鱼一般以鱼粮、红虫、水蚤等作为主要食物。",
		"苹果主要产自山东烟台，富含维生素 C，口感脆甜，成熟于秋季", "苹果主要产自陕西洛川，富含膳食纤维，口感酸甜，成熟于秋季", "苹果主要产自新疆阿克苏，富含果胶，口感清甜，成熟于秋季", "香蕉主要产自海南，富含钾元素，口感软糯，成熟于全年", "香蕉主要产自广东，富含碳水化合物，口感绵密，成熟于全年", "香蕉主要产自云南，富含维生素 B6，口感香甜，成熟于全年", "橙子主要产自江西赣南，富含维生素 C，口感酸甜，成熟于冬季", "橙子主要产自湖北秭归，富含柠檬酸，口感清甜，成熟于冬季", "橙子主要产自湖南麻阳，富含胡萝卜素，口感微酸，成熟于冬季", "橘子主要产自浙江台州，富含维生素 C，口感清甜，成熟于秋季", "橘子主要产自福建漳州，富含膳食纤维，口感酸甜，成熟于秋季", "橘子主要产自四川眉山，富含果胶，口感微甜，成熟于秋季", "葡萄主要产自新疆吐鲁番，富含花青素，口感多汁，成熟于夏季", "葡萄主要产自河北宣化，富含白藜芦醇，口感脆甜，成熟于夏季", "葡萄主要产自山东平度，富含葡萄糖，口感酸甜，成熟于夏季", "草莓主要产自辽宁丹东，富含维生素 C，口感软糯，成熟于春季", "草莓主要产自江苏句容，富含叶酸，口感清甜，成熟于春季", "草莓主要产自安徽长丰，富含花青素，口感微酸，成熟于春季", "西瓜主要产自海南三亚，富含水分，口感沙甜，成熟于夏季", "西瓜主要产自山东东明，富含番茄红素，口感脆甜，成熟于夏季", "西瓜主要产自河南开封，富含果糖，口感多汁，成熟于夏季", "芒果主要产自海南三亚，富含维生素 A，口感绵密，成熟于夏季", "芒果主要产自广西百色，富含胡萝卜素，口感香甜，成熟于夏季", "芒果主要产自云南景洪，富含膳食纤维，口感软糯，成熟于夏季", "菠萝主要产自广东湛江，富含维生素 C，口感酸甜，成熟于春季", "菠萝主要产自海南海口，富含菠萝蛋白酶，口感清爽，成熟于春季", "菠萝主要产自福建莆田，富含果糖，口感微涩，成熟于春季", "梨主要产自河北赵县，富含水分，口感脆甜，成熟于秋季", "梨主要产自安徽砀山，富含膳食纤维，口感清甜，成熟于秋季", "梨主要产自山东莱阳，富含果胶，口感多汁，成熟于秋季", "桃子主要产自江苏阳山，富含维生素 C，口感软糯，成熟于夏季", "桃子主要产自山东肥城，富含钾元素，口感清甜，成熟于夏季", "桃子主要产自浙江奉化，富含果酸，口感酸甜，成熟于夏季", "李子主要产自四川眉山，富含维生素 C，口感微酸，成熟于夏季", "李子主要产自贵州镇宁，富含花青素，口感酸甜，成熟于夏季", "李子主要产自广东韶关，富含膳食纤维，口感清爽，成熟于夏季", "柚子主要产自福建平和，富含维生素 C，口感清甜，成熟于秋季", "柚子主要产自广东梅州，富含柚皮苷，口感微苦，成熟于秋季", "柚子主要产自广西容县，富含膳食纤维，口感多汁，成熟于秋季", "柠檬主要产自四川安岳，富含柠檬酸，口感极酸，成熟于秋季", "柠檬主要产自广东湛江，富含维生素 C，口感酸涩，成熟于秋季", "柠檬主要产自云南瑞丽，富含黄酮类物质，口感清酸，成熟于秋季", "火龙果主要产自海南，富含花青素，口感清甜，成熟于全年", "火龙果主要产自广西，富含膳食纤维，口感软糯，成熟于全年", "火龙果主要产自广东，富含维生素 B 族，口感清爽，成熟于全年", "猕猴桃主要产自陕西眉县，富含维生素 C，口感酸甜，成熟于秋季", "猕猴桃主要产自四川浦江，富含叶酸，口感软糯，成熟于秋季", "猕猴桃主要产自贵州修文，富含膳食纤维，口感微酸，成熟于秋季", "石榴主要产自陕西临潼，富含石榴多酚，口感酸甜，成熟于秋季", "石榴主要产自云南蒙自，富含花青素，口感多汁，成熟于秋季", "石榴主要产自安徽怀远，富含维生素 C，口感清甜，成熟于秋季", "山楂主要产自山东青州，富含山楂酸，口感极酸，成熟于秋季", "山楂主要产自河北兴隆，富含黄酮类物质，口感微甜，成熟于秋季", "山楂主要产自山西晋城，富含维生素 C，口感酸涩，成熟于秋季", "樱桃主要产自山东烟台，富含铁元素，口感清甜，成熟于春季", "樱桃主要产自辽宁大连，富含花青素，口感酸甜，成熟于春季", "樱桃主要产自四川简阳，富含维生素 C，口感软糯，成熟于春季", "荔枝主要产自广东茂名，富含葡萄糖，口感香甜，成熟于夏季", "荔枝主要产自福建漳州，富含维生素 C，口感软糯，成熟于夏季", "荔枝主要产自广西灵山，富含果糖，口感清甜，成熟于夏季", "龙眼主要产自广东高州，富含葡萄糖，口感绵密，成熟于夏季", "龙眼主要产自福建莆田，富含维生素 B 族，口感香甜，成熟于夏季", "龙眼主要产自广西玉林，富含铁元素，口感软糯，成熟于夏季", "木瓜主要产自海南，富含木瓜蛋白酶，口感绵密，成熟于全年", "木瓜主要产自广东，富含维生素 A，口感清甜，成熟于全年", "木瓜主要产自广西，富含膳食纤维，口感软糯，成熟于全年", "哈密瓜主要产自新疆哈密，富含果糖，口感脆甜，成熟于夏季", "哈密瓜主要产自新疆吐鲁番，富含水分，口感沙甜，成熟于夏季", "哈密瓜主要产自甘肃敦煌，富含维生素 C，口感多汁，成熟于夏季", "桑葚主要产自新疆，富含花青素，口感酸甜，成熟于春季", "桑葚主要产自江苏，富含维生素 C，口感软糯，成熟于春季", "桑葚主要产自浙江，富含白藜芦醇，口感微甜，成熟于春季", "杨梅主要产自浙江仙居，富含维生素 C，口感酸甜，成熟于夏季", "杨梅主要产自福建龙海，富含花青素，口感微，富含花青素，口感微酸，成熟于夏季", "杨梅主要产自广东汕头，富含果酸，口感清甜，成熟于夏季", "油桃主要产自山东，富含维生素 C，口感脆甜，成熟于夏季", "油桃主要产自河北，富含膳食纤维，口感清爽，成熟于夏季", "油桃主要产自河南，富含果糖，口感酸甜，成熟于夏季", "杏主要产自新疆库车，富含胡萝卜素，口感酸甜，成熟于夏季", "杏主要产自河北巨鹿，富含维生素 A，口感软糯，成熟于夏季", "杏主要产自山西运城，富含果酸，口感微甜，成熟于夏季", "枣主要产自新疆和田，富含维生素 C，口感脆甜，成熟于秋季", "枣主要产自山东乐陵，富含铁元素，口感软糯，成熟于秋季", "枣主要产自河北沧州，富含膳食纤维，口感清甜，成熟于秋季", "柿子主要产自陕西富平，富含鞣酸，口感软糯，成熟于秋季", "柿子主要产自广西恭城，富含维生素 C，口感清甜，成熟于秋季", "柿子主要产自河南荥阳，富含果糖，口感沙甜，成熟于秋季", "百香果主要产自广西，富含维生素 C，口感酸甜，成熟于全年", "百香果主要产自海南，富含果酸，口感清香，成熟于全年", "百香果主要产自云南，富含膳食纤维，口感微酸，成熟于全年", "莲雾主要产自海南，富含水分，口感清甜，成熟于夏季", "莲雾主要产自广东，富含维生素 C，口感清爽，成熟于夏季", "莲雾主要产自福建，富含果糖，口感微脆，成熟于夏季", "芭乐主要产自福建，富含维生素 C，口感软糯，成熟于全年", "芭乐主要产自广东，富含膳食纤维，口感清甜，成熟于全年", "芭乐主要产自台湾，富含果酸，口感微酸，成熟于全年", "金桔主要产自广西融安，富含维生素 C，口感清甜，成熟于冬季", "金桔主要产自湖南浏阳，富含果胶，口感微酸，成熟于冬季", "金桔主要产自江西遂川，富含果糖，口感脆爽，成熟于冬季", "山竹主要产自海南，富含氧杂蒽酮，口感绵密，成熟于夏季",
	}
	//now := time.Now()

	modelInstance := ollamaEmbedder.New(
		ollamaEmbedder.WithHost("http://localhost:11434"),
		ollamaEmbedder.WithModel("nomic-embed-text:latest"),
	)

	// 向量写入
	for _, knowledgeInfo := range knowledgeInfos {
		embedding, err := modelInstance.GetEmbedding(ctx, knowledgeInfo)
		if err != nil {
			return err
		}
		fmt.Printf("向量维度: %d\n", len(embedding))
		err = store.Add(ctx, &document.Document{
			ID:      uuid.New().String(),
			Content: knowledgeInfo,
		}, embedding)
		if err != nil {
			return err
		}
	}
	return nil
}

func initQdrantStore(ctx context.Context) (vectorstore.VectorStore, error) {
	store, err := qdrant.New(ctx, qdrant.WithHost("localhost"), qdrant.WithPort(6334), qdrant.WithCollectionName("test_collection"))
	if err != nil {
		return nil, err
	}
	return store, nil
}

func initPgvectorStore() (vectorstore.VectorStore, error) {
	// pgvector
	store, err := pgvector.New(
		pgvector.WithHost("localhost"),
		pgvector.WithPort(5432),
		pgvector.WithDatabase("test_collection"),
		pgvector.WithTable("test"),
		pgvector.WithUser("lemon_lyue"),
		pgvector.WithEmbeddingField("embedding_text"),
		pgvector.WithUpdatedAtField("updated_at"),
		pgvector.WithCreatedAtField("created_at"),
	)
	if err != nil {
		log.Fatalf("Failed to create vector store: %v", err)
	}
	return store, nil
}
